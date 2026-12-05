//! Per-Layer Embedding (PLE) for `looped_qwen4_moe` (`qwen4_moe` / `qwen4_exp`):
//! - Exact SplitMix64 + prime-table n-gram hashing with EOS-reset shifts
//! - On-demand POSIX `pread` over 128-shard 5-bit/8-bit affine safetensors (keeps 14.1 GB PLE table off GPU RAM!)
//! - In-memory dense BF16/F32 fallback for tiny conformance fixtures
//! - Per-slot `(ple_prev, ple_conv_state)` state table with batched decode support and `pos == 0` reset
//! - Exact `GroupedRMSNorm` + signed-sqrt gate + dilated depthwise `conv1d` + `silu`

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const arr_util = kit.mlx_array;
const quant_abi = kit.abi.quant;
const config = @import("config.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Linear = kit.bases.kda_hybrid.trunk.Linear;
const QuantMode = @FieldType(Linear, "mode");
const gpa = std.heap.c_allocator;

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

pub const MAX_NGRAM_SIZE: usize = 8;
pub const MAX_NGRAM_HEADS: usize = 32;

pub const HashParams = struct {
    ngram_size: u32 = 3,
    context_len: u32 = 2,
    heads_per_ngram: u32 = 8,
    ngram_heads: u32 = 16,
    head_dim: u32 = 128,
    eos_id: u32 = 248044,
    total_rows: u64 = 0,
    multipliers: [MAX_NGRAM_SIZE]i64 = @splat(1),
    vocab_sizes: [MAX_NGRAM_HEADS]i64 = @splat(1),
    vocab_offsets: [MAX_NGRAM_HEADS]i64 = @splat(0),
};

fn splitmix64(value: u64) u64 {
    var v = value +% SPLITMIX_GAMMA;
    v = (v ^ (v >> 30)) *% SPLITMIX_M1;
    v = (v ^ (v >> 27)) *% SPLITMIX_M2;
    return v ^ (v >> 31);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

pub fn buildDefaultHash(c: *const config.Config, ple_index: u32) HashParams {
    var h: HashParams = .{
        .ngram_size = c.ngram_size,
        .context_len = if (c.ngram_size > 0) c.ngram_size - 1 else 0,
        .heads_per_ngram = c.heads_per_ngram,
        .ngram_heads = (if (c.ngram_size > 0) c.ngram_size - 1 else 0) * c.heads_per_ngram,
        .eos_id = c.ngram_eos_id,
    };
    if (h.ngram_heads > 0) {
        h.head_dim = c.ple_embed_dim / h.ngram_heads;
    }
    const max_long: u64 = (@as(u64, 1) << 63) - 1;
    const vocab_u: u64 = @max(@as(u64, c.vocab_size), 1);
    const half_bound: u64 = @max((max_long / vocab_u) / 2, 1);
    const base_seed: u64 = c.seed +% (PRIME_1 *% @as(u64, ple_index));
    for (0..@min(h.ngram_size, MAX_NGRAM_SIZE)) |i| {
        const v = base_seed +% (SPLITMIX_GAMMA *% @as(u64, i + 1));
        h.multipliers[i] = @intCast(2 * (splitmix64(v) % half_bound) + 1);
    }

    var p: u64 = if (c.ngram_vocab_size_base > 1) c.ngram_vocab_size_base - 1 else 1;
    const target_first: u64 = @as(u64, ple_index) * @as(u64, h.ngram_heads) + 1;
    var total: u64 = 0;
    var seen: u64 = 0;
    var count: usize = 0;
    while (count < @min(h.ngram_heads, MAX_NGRAM_HEADS)) {
        p += 1;
        while (!isPrime(p)) p += 1;
        seen += 1;
        if (seen >= target_first) {
            h.vocab_sizes[count] = @intCast(p);
            h.vocab_offsets[count] = @intCast(total);
            total += p;
            count += 1;
        }
    }
    const div: u64 = @max(c.make_ngram_vocab_size_divisible_by, 1);
    h.total_rows = ((total + div - 1) / div) * div;
    return h;
}

/// Computes `S * h.ngram_heads` n-gram table row IDs for a single sequence and updates `prev` in place.
pub fn computeNgramIds(
    h: *const HashParams,
    prev: *[MAX_NGRAM_SIZE]u32,
    tokens: []const u32,
    out_ids: []u64,
) !void {
    const ctx_len: usize = h.context_len;
    const seq_len: usize = tokens.len;
    const total_len: usize = ctx_len + seq_len;
    const ng_size: usize = h.ngram_size;
    const hpn: usize = h.heads_per_ngram;
    const n_heads: usize = h.ngram_heads;

    var stack_hist: [1024]u32 = undefined;
    const hist: []u32 = if (total_len <= stack_hist.len)
        stack_hist[0..total_len]
    else
        try gpa.alloc(u32, total_len);
    defer if (total_len > stack_hist.len) gpa.free(hist);

    for (0..ctx_len) |i| hist[i] = prev[i];
    @memcpy(hist[ctx_len..total_len], tokens);

    // Update prev to the trailing ctx_len tokens of history.
    for (0..ctx_len) |i| {
        prev[i] = hist[total_len - ctx_len + i];
    }

    var last_eos: i64 = -1;
    var shifted: [MAX_NGRAM_SIZE]i64 = @splat(0);
    for (0..total_len) |t| {
        const ti: i64 = @intCast(t);
        const pos_in_seg: i64 = ti - (last_eos + 1);
        const cur_tok: u32 = hist[t];

        if (t >= ctx_len) {
            const j: usize = t - ctx_len;
            shifted[0] = @intCast(cur_tok);
            for (1..ng_size) |s| {
                const si: i64 = @intCast(s);
                if (pos_in_seg >= si and t >= s) {
                    shifted[s] = @intCast(hist[t - s]);
                } else {
                    shifted[s] = @intCast(h.eos_id);
                }
            }
            const base_out = j * n_heads;
            var head_cursor: usize = 0;
            var ng: usize = 2;
            while (ng <= ng_size) : (ng += 1) {
                var mixed: i64 = shifted[0] *% h.multipliers[0];
                for (1..ng) |p_i| {
                    mixed ^= (shifted[p_i] *% h.multipliers[p_i]);
                }
                for (0..hpn) |_| {
                    const vs = h.vocab_sizes[head_cursor];
                    const vo = h.vocab_offsets[head_cursor];
                    // Positive modulo matching mx.remainder(mixed, vs)
                    const rem: i64 = @mod(mixed, vs);
                    out_ids[base_out + head_cursor] = @intCast(rem + vo);
                    head_cursor += 1;
                }
            }
        }

        if (cur_tok == h.eos_id) {
            last_eos = ti;
        }
    }
}

// ── On-demand POSIX `pread` table over sharded safetensors ──

const ShardDesc = struct {
    row_start: u64 = 0,
    row_count: u64 = 0,
    w_fd_idx: u16 = 0,
    s_fd_idx: u16 = 0,
    b_fd_idx: u16 = 0,
    w_offset: u64 = 0,
    s_offset: u64 = 0,
    b_offset: u64 = 0,
    has_scales: bool = false,
    has_biases: bool = false,
};

const OpenFile = struct {
    name: []u8,
    fd: std.c.fd_t,
    data_start: u64,
    hdr_json: []u8,
};

pub const PreadShardedTable = struct {
    fds: []std.c.fd_t = &.{},
    shards: []ShardDesc = &.{},
    uniform_rows: u64 = 0,
    w_cols: u32 = 0,
    s_cols: u32 = 0,
    w_row_bytes: usize = 0,
    s_row_bytes: usize = 0,
    b_row_bytes: usize = 0,
    w_dtype: mlx.mlx_dtype = .uint32,
    s_dtype: mlx.mlx_dtype = .bfloat16,
    bits: u32 = 5,
    group_size: u32 = 64,
    quantized: bool = true,
    total_disk_bytes: u64 = 0,

    pub fn deinit(self: *PreadShardedTable) void {
        for (self.fds) |fd| {
            if (fd >= 0) _ = std.c.close(fd);
        }
        if (self.fds.len > 0) gpa.free(self.fds);
        if (self.shards.len > 0) gpa.free(self.shards);
        self.* = .{};
    }

    fn preadExact(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
        var got: usize = 0;
        while (got < dst.len) {
            const n = std.c.pread(fd, dst[got..].ptr, dst.len - got, @intCast(offset + got));
            if (n < 0) {
                if (std.c._errno().* == @intFromEnum(std.posix.E.INTR)) continue;
                return error.PlePreadFailed;
            }
            if (n == 0) return error.PleUnexpectedEof;
            got += @intCast(n);
        }
    }

    fn locate(self: *const PreadShardedTable, row_id: u64) !struct { shard: *const ShardDesc, local: u64 } {
        if (self.shards.len == 0) return error.PleEmptyTable;
        if (self.uniform_rows > 0) {
            const idx = row_id / self.uniform_rows;
            if (idx < self.shards.len) {
                const sh = &self.shards[idx];
                const loc = row_id - sh.row_start;
                if (loc < sh.row_count) return .{ .shard = sh, .local = loc };
            }
        }
        var lo: usize = 0;
        var hi: usize = self.shards.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sh = &self.shards[mid];
            if (row_id < sh.row_start) {
                hi = mid;
            } else if (row_id >= sh.row_start + sh.row_count) {
                lo = mid + 1;
            } else {
                return .{ .shard = sh, .local = row_id - sh.row_start };
            }
        }
        return error.PleRowOutOfRange;
    }

    pub fn gather(
        self: *const PreadShardedTable,
        g: *Graph,
        row_ids: []const u64,
        head_dim: u32,
        act: mlx.mlx_dtype,
    ) !Array {
        const n = row_ids.len;
        const w_buf = try gpa.alloc(u8, n * self.w_row_bytes);
        defer gpa.free(w_buf);

        if (!self.quantized) {
            for (row_ids, 0..) |rid, i| {
                const loc = try self.locate(rid);
                try preadExact(
                    self.fds[loc.shard.w_fd_idx],
                    w_buf[i * self.w_row_bytes ..][0..self.w_row_bytes],
                    loc.shard.w_offset + loc.local * self.w_row_bytes,
                );
            }
            const sh = [_]c_int{ @intCast(n), @intCast(head_dim) };
            const arr = try g.adopt(mlx.mlx_array_new_data(w_buf.ptr, &sh, 2, self.w_dtype));
            return if (ops.dtype(arr) == act) arr else g.astype(arr, act);
        }

        const s_buf = try gpa.alloc(u8, n * self.s_row_bytes);
        defer gpa.free(s_buf);
        const b_buf = try gpa.alloc(u8, n * self.b_row_bytes);
        defer gpa.free(b_buf);

        var has_biases = false;
        for (row_ids, 0..) |rid, i| {
            const loc = try self.locate(rid);
            const sd = loc.shard;
            try preadExact(
                self.fds[sd.w_fd_idx],
                w_buf[i * self.w_row_bytes ..][0..self.w_row_bytes],
                sd.w_offset + loc.local * self.w_row_bytes,
            );
            try preadExact(
                self.fds[sd.s_fd_idx],
                s_buf[i * self.s_row_bytes ..][0..self.s_row_bytes],
                sd.s_offset + loc.local * self.s_row_bytes,
            );
            if (sd.has_biases and self.b_row_bytes > 0) {
                has_biases = true;
                try preadExact(
                    self.fds[sd.b_fd_idx],
                    b_buf[i * self.b_row_bytes ..][0..self.b_row_bytes],
                    sd.b_offset + loc.local * self.b_row_bytes,
                );
            }
        }

        var sub = g.scope();
        defer sub.deinit();
        const w_sh = [_]c_int{ @intCast(n), @intCast(self.w_cols) };
        const s_sh = [_]c_int{ @intCast(n), @intCast(self.s_cols) };
        const w_arr = try sub.adopt(mlx.mlx_array_new_data(w_buf.ptr, &w_sh, 2, self.w_dtype));
        const s_arr = try sub.adopt(mlx.mlx_array_new_data(s_buf.ptr, &s_sh, 2, self.s_dtype));
        const b_arr: Array = if (has_biases)
            try sub.adopt(mlx.mlx_array_new_data(b_buf.ptr, &s_sh, 2, self.s_dtype))
        else
            .{};

        const mode_cstr: [*:0]const u8 = "affine";
        const dq_opt: mlx.mlx_optional_dtype = .{ .value = act, .has_value = true };
        const dq = try sub.call(mlx.mlx_dequantize, .{
            w_arr,
            s_arr,
            b_arr,
            mlx.mlx_optional_int.some(@intCast(self.group_size)),
            mlx.mlx_optional_int.some(@intCast(self.bits)),
            mode_cstr,
            Array{},
            dq_opt,
        });
        return g.keep(if (ops.dtype(dq) == act) dq else try sub.astype(dq, act));
    }
};

fn parseStDtype(s: []const u8) !struct { dt: mlx.mlx_dtype, elem_bytes: usize } {
    if (std.mem.eql(u8, s, "U32")) return .{ .dt = .uint32, .elem_bytes = 4 };
    if (std.mem.eql(u8, s, "BF16")) return .{ .dt = .bfloat16, .elem_bytes = 2 };
    if (std.mem.eql(u8, s, "F16")) return .{ .dt = .float16, .elem_bytes = 2 };
    if (std.mem.eql(u8, s, "F32")) return .{ .dt = .float32, .elem_bytes = 4 };
    if (std.mem.eql(u8, s, "U8")) return .{ .dt = .uint8, .elem_bytes = 1 };
    return error.UnsupportedPleDtype;
}

const TensorHdr = struct {
    dt: mlx.mlx_dtype,
    elem_bytes: usize,
    rows: u64,
    cols: u32,
    start: u64,
    end: u64,
};

fn lookupHeaderEntry(hdr_root: std.json.Value, key: []const u8) !TensorHdr {
    if (hdr_root != .object) return error.InvalidSafetensorsHeader;
    const entry = hdr_root.object.get(key) orelse return error.MissingPleShardTensor;
    if (entry != .object) return error.InvalidSafetensorsHeader;
    const dt_v = entry.object.get("dtype") orelse return error.InvalidSafetensorsHeader;
    const sh_v = entry.object.get("shape") orelse return error.InvalidSafetensorsHeader;
    const off_v = entry.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
    if (dt_v != .string or sh_v != .array or off_v != .array) return error.InvalidSafetensorsHeader;
    if (sh_v.array.items.len != 2 or off_v.array.items.len != 2) return error.InvalidPleShardShape;
    const dt_info = try parseStDtype(dt_v.string);
    const rows: u64 = @intCast(sh_v.array.items[0].integer);
    const cols: u32 = @intCast(sh_v.array.items[1].integer);
    const s: u64 = @intCast(off_v.array.items[0].integer);
    const e: u64 = @intCast(off_v.array.items[1].integer);
    return .{
        .dt = dt_info.dt,
        .elem_bytes = dt_info.elem_bytes,
        .rows = rows,
        .cols = cols,
        .start = s,
        .end = e,
    };
}

/// Scans `model.safetensors.index.json` in `model_dir` for sharded PLE tensors
/// (`<prefix>.layers.<ple_phys>.ple.ple_embedding.ngram_embedding.shards.{0..K-1}.*`)
/// and opens POSIX file descriptors for zero-GPU-RAM on-demand `pread`.
pub fn openShardedTable(
    model_dir: []const u8,
    prefix: []const u8,
    ple_phys: u32,
    head_dim: u32,
    split_parts: u32,
    default_bits: u32,
    default_gs: u32,
) !?PreadShardedTable {
    const io = std.Io.Threaded.global_single_threaded.io();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const idx_path = try std.fmt.bufPrint(&path_buf, "{s}/model.safetensors.index.json", .{model_dir});
    const idx_bytes = std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(idx_bytes);

    const parsed_idx = std.json.parseFromSlice(std.json.Value, gpa, idx_bytes, .{}) catch return null;
    defer parsed_idx.deinit();
    if (parsed_idx.value != .object) return null;
    const wm_v = parsed_idx.value.object.get("weight_map") orelse return null;
    if (wm_v != .object) return null;
    const wm = wm_v.object;

    var key_buf: [320]u8 = undefined;
    const probe_key = try std.fmt.bufPrint(
        &key_buf,
        "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.0.weight",
        .{ prefix, ple_phys },
    );
    if (wm.get(probe_key) == null) return null;

    // Count contiguous shards 0..K-1
    var n_shards: u32 = 0;
    const max_parts: u32 = @max(split_parts, 512);
    while (n_shards < max_parts) : (n_shards += 1) {
        const k = try std.fmt.bufPrint(
            &key_buf,
            "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.weight",
            .{ prefix, ple_phys, n_shards },
        );
        if (wm.get(k) == null) break;
    }
    if (n_shards == 0) return null;

    // Open unique safetensors shard files and parse their headers once.
    const Opened = struct {
        fname: []u8,
        fd: std.c.fd_t,
        data_start: u64,
        hdr: std.json.Parsed(std.json.Value),
        hdr_buf: []u8,
    };
    var opened: std.ArrayList(Opened) = .empty;
    defer {
        for (opened.items) |*o| {
            o.hdr.deinit();
            gpa.free(o.hdr_buf);
            gpa.free(o.fname);
        }
        opened.deinit(gpa);
    }
    errdefer {
        for (opened.items) |o| {
            if (o.fd >= 0) _ = std.c.close(o.fd);
        }
    }

    const ensureFile = struct {
        fn call(list: *std.ArrayList(Opened), dir: []const u8, fname: []const u8) !u16 {
            for (list.items, 0..) |o, idx| {
                if (std.mem.eql(u8, o.fname, fname)) return @intCast(idx);
            }
            var fp_buf: [std.fs.max_path_bytes]u8 = undefined;
            const fp = try std.fmt.bufPrint(&fp_buf, "{s}/{s}", .{ dir, fname });
            if (fp.len >= fp_buf.len) return error.NameTooLong;
            fp_buf[fp.len] = 0;
            const fpz: [:0]const u8 = fp_buf[0..fp.len :0];
            const fd = std.c.open(fpz, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.FileNotFound;
            errdefer _ = std.c.close(fd);

            var len_bytes: [8]u8 = undefined;
            try PreadShardedTable.preadExact(fd, &len_bytes, 0);
            const hlen: u64 = std.mem.readInt(u64, &len_bytes, .little);
            if (hlen == 0 or hlen > (64 << 20)) return error.InvalidSafetensorsHeader;
            const hdr_buf = try gpa.alloc(u8, @intCast(hlen));
            errdefer gpa.free(hdr_buf);
            try PreadShardedTable.preadExact(fd, hdr_buf, 8);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, hdr_buf, .{});
            errdefer parsed.deinit();
            const dup_name = try gpa.dupe(u8, fname);
            errdefer gpa.free(dup_name);
            try list.append(gpa, .{
                .fname = dup_name,
                .fd = fd,
                .data_start = 8 + hlen,
                .hdr = parsed,
                .hdr_buf = hdr_buf,
            });
            return @intCast(list.items.len - 1);
        }
    }.call;

    const shards = try gpa.alloc(ShardDesc, n_shards);
    errdefer gpa.free(shards);

    var tbl: PreadShardedTable = .{ .shards = shards };
    var row_cursor: u64 = 0;
    var uniform: ?u64 = null;
    var all_uniform = true;

    for (0..n_shards) |si| {
        const wk = try std.fmt.bufPrint(
            &key_buf,
            "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.weight",
            .{ prefix, ple_phys, si },
        );
        const w_fname_v = wm.get(wk) orelse return error.MissingPleShardTensor;
        const w_fidx = try ensureFile(&opened, model_dir, w_fname_v.string);
        const w_hdr = try lookupHeaderEntry(opened.items[w_fidx].hdr.value, wk);

        var sd: ShardDesc = .{
            .row_start = row_cursor,
            .row_count = w_hdr.rows,
            .w_fd_idx = w_fidx,
            .w_offset = opened.items[w_fidx].data_start + w_hdr.start,
        };
        tbl.total_disk_bytes += (w_hdr.end - w_hdr.start);

        if (si == 0) {
            tbl.w_cols = w_hdr.cols;
            tbl.w_dtype = w_hdr.dt;
            tbl.w_row_bytes = @as(usize, w_hdr.cols) * w_hdr.elem_bytes;
            uniform = w_hdr.rows;
        } else if (uniform.? != w_hdr.rows) {
            all_uniform = false;
        }

        const sk = try std.fmt.bufPrint(
            &key_buf,
            "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.scales",
            .{ prefix, ple_phys, si },
        );
        if (wm.get(sk)) |s_fname_v| {
            const s_fidx = try ensureFile(&opened, model_dir, s_fname_v.string);
            const s_hdr = try lookupHeaderEntry(opened.items[s_fidx].hdr.value, sk);
            sd.has_scales = true;
            sd.s_fd_idx = s_fidx;
            sd.s_offset = opened.items[s_fidx].data_start + s_hdr.start;
            tbl.total_disk_bytes += (s_hdr.end - s_hdr.start);
            if (si == 0) {
                tbl.quantized = true;
                tbl.s_cols = s_hdr.cols;
                tbl.s_dtype = s_hdr.dt;
                tbl.s_row_bytes = @as(usize, s_hdr.cols) * s_hdr.elem_bytes;
                const gs: u32 = if (head_dim > 0 and s_hdr.cols > 0) head_dim / s_hdr.cols else default_gs;
                const bits: u32 = if (head_dim > 0) (w_hdr.cols * 32) / head_dim else default_bits;
                tbl.group_size = if (gs > 0) gs else 64;
                tbl.bits = if (bits > 0) bits else 5;
            }
        } else if (si == 0) {
            tbl.quantized = false;
        }

        const bk = try std.fmt.bufPrint(
            &key_buf,
            "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.biases",
            .{ prefix, ple_phys, si },
        );
        if (wm.get(bk)) |b_fname_v| {
            const b_fidx = try ensureFile(&opened, model_dir, b_fname_v.string);
            const b_hdr = try lookupHeaderEntry(opened.items[b_fidx].hdr.value, bk);
            sd.has_biases = true;
            sd.b_fd_idx = b_fidx;
            sd.b_offset = opened.items[b_fidx].data_start + b_hdr.start;
            tbl.total_disk_bytes += (b_hdr.end - b_hdr.start);
            if (si == 0) {
                tbl.b_row_bytes = @as(usize, b_hdr.cols) * b_hdr.elem_bytes;
            }
        }

        shards[si] = sd;
        row_cursor += w_hdr.rows;
    }

    tbl.uniform_rows = if (all_uniform) (uniform orelse 0) else 0;
    const fds = try gpa.alloc(std.c.fd_t, opened.items.len);
    for (opened.items, 0..) |o, i| fds[i] = o.fd;
    tbl.fds = fds;
    return tbl;
}

// ── Per-slot state & PLELayer runtime ──

pub const SlotState = struct {
    prev: [MAX_NGRAM_SIZE]u32 = @splat(0),
    conv_state: Array = .{},
    next_pos: u32 = 0,
    // Verify rollback snapshot (for speculative PLD partial accept)
    snap_valid: bool = false,
    snap_start_pos: u32 = 0,
    snap_len: u32 = 0,
    snap_prev: [MAX_NGRAM_SIZE]u32 = @splat(0),
    snap_tokens: [64]u32 = @splat(0),
    snap_conv_window: Array = .{},
    initialized: bool = false,

    pub fn clearSnap(self: *SlotState) void {
        if (self.snap_conv_window.ctx != null) {
            _ = mlx.mlx_array_free(self.snap_conv_window);
            self.snap_conv_window = .{};
        }
        self.snap_valid = false;
        self.snap_len = 0;
    }

    pub fn deinit(self: *SlotState) void {
        self.clearSnap();
        if (self.conv_state.ctx != null) {
            _ = mlx.mlx_array_free(self.conv_state);
            self.conv_state = .{};
        }
        self.next_pos = 0;
        self.initialized = false;
    }
};

pub const TableStorage = union(enum) {
    none,
    in_memory: Array, // [rows, head_dim] dense BF16/F32 (conformance fixture)
    sharded_pread: PreadShardedTable,
};

pub const PleLayer = struct {
    hash: HashParams = .{},
    table: TableStorage = .none,
    key_proj: Linear = .{},
    value_proj: Linear = .{},
    norm_key: Array = .{}, // [hc, H] 1-centered
    norm_query: Array = .{}, // [hc, H] 1-centered
    norm_conv: Array = .{}, // [hc, H] 1-centered
    conv_w: Array = .{}, // [hc * H, kernel, 1] act dtype
    hc_count: c_int = 4,
    hidden_size: c_int = 2048,
    conv_kernel_size: c_int = 4,
    conv_dilation: c_int = 3,
    conv_state_len: c_int = 9,
    eps: f32 = 1e-6,
    act: mlx.mlx_dtype = .bfloat16,
    slots: std.AutoHashMapUnmanaged(u32, SlotState) = .empty,

    pub fn deinit(self: *PleLayer) void {
        var it = self.slots.iterator();
        while (it.next()) |e| e.value_ptr.deinit();
        self.slots.deinit(gpa);
        switch (self.table) {
            .sharded_pread => |*t| t.deinit(),
            .in_memory => {}, // owned by Model.owned
            .none => {},
        }
        self.table = .none;
    }

    pub fn releaseSlot(self: *PleLayer, slot_id: u32) void {
        if (self.slots.fetchRemove(slot_id)) |kv| {
            var st = kv.value;
            st.deinit();
        }
    }

    fn getOrResetSlot(self: *PleLayer, g: *Graph, slot_id: u32, pos: u32) !*SlotState {
        const entry = try self.slots.getOrPut(gpa, slot_id);
        if (!entry.found_existing) {
            entry.value_ptr.* = .{};
        }
        const st = entry.value_ptr;
        if (!st.initialized or pos == 0) {
            st.deinit();
            @memset(&st.prev, self.hash.eos_id);
            st.next_pos = 0;
            st.initialized = true;
            return st;
        }
        // Rollback on speculative verify partial accept (pos moved backwards into last verify window)
        if (pos < st.next_pos and st.snap_valid and pos >= st.snap_start_pos and pos <= st.snap_start_pos + st.snap_len) {
            const kept: usize = pos - st.snap_start_pos;
            const ctx_len: usize = self.hash.context_len;
            var hist_buf: [MAX_NGRAM_SIZE + 64]u32 = undefined;
            for (0..ctx_len) |i| hist_buf[i] = st.snap_prev[i];
            for (0..kept) |i| hist_buf[ctx_len + i] = st.snap_tokens[i];
            const total = ctx_len + kept;
            for (0..ctx_len) |i| st.prev[i] = hist_buf[total - ctx_len + i];
            if (st.snap_conv_window.ctx != null) {
                const cslen: c_int = self.conv_state_len;
                const kept_c: c_int = @intCast(kept);
                var sub = g.scope();
                defer sub.deinit();
                const sl = try sub.sliceAxis(st.snap_conv_window, 1, kept_c, kept_c + cslen);
                const owned = try arr_util.materializedOwnedCopy(g.s, sl);
                if (st.conv_state.ctx != null) _ = mlx.mlx_array_free(st.conv_state);
                st.conv_state = owned;
            }
            st.next_pos = pos;
        } else if (pos < st.next_pos) {
            // New request reusing slot from a hot prefix cache checkpoint (outside verify rollback window)
            st.deinit();
            @memset(&st.prev, self.hash.eos_id);
            st.next_pos = pos;
            st.initialized = true;
        }
        return st;
    }

    fn groupedRmsNorm(g: *Graph, x: Array, w_hc_h: Array, b: c_int, s: c_int, hc: c_int, h: c_int, eps: f32) !Array {
        var sub = g.scope();
        defer sub.deinit();
        const x4 = try sub.reshape(x, &.{ b, s, hc, h });
        const normed = try sub.rmsNorm(x4, Array{}, eps);
        const w_cast = if (ops.dtype(w_hc_h) == ops.dtype(normed)) w_hc_h else try sub.astype(w_hc_h, ops.dtype(normed));
        const scaled = try sub.mul(normed, w_cast);
        return g.keep(try sub.reshape(scaled, &.{ b, s, hc * h }));
    }

    /// Reads `[B, S]` token IDs as host `u32`s from either `host_tokens` or device `ids_arr`.
    pub fn extractTokensHost(host_tokens: []const u32, ids_arr: Array, n_total: usize, out: []u32) !void {
        if (host_tokens.len == n_total) {
            @memcpy(out, host_tokens);
            return;
        }
        try mlx.check(mlx.mlx_array_eval(ids_arr));
        const dt = mlx.mlx_array_dtype(ids_arr);
        switch (dt) {
            .int32 => {
                const ptr = mlx.mlx_array_data_int32(ids_arr) orelse return error.UnreadableTokenIds;
                for (0..n_total) |i| out[i] = @intCast(ptr[i]);
            },
            .uint32 => {
                const ptr = mlx.mlx_array_data_uint32(ids_arr) orelse return error.UnreadableTokenIds;
                @memcpy(out, ptr[0..n_total]);
            },
            else => {
                var cast = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cast);
                try mlx.check(mlx.mlx_astype(&cast, ids_arr, .int32, mlx.gpuStream()));
                try mlx.check(mlx.mlx_array_eval(cast));
                const ptr = mlx.mlx_array_data_int32(cast) orelse return error.UnreadableTokenIds;
                for (0..n_total) |i| out[i] = @intCast(ptr[i]);
            },
        }
    }

    /// Runs `hidden + PLELayer(hidden, input_ids)` on widened 4-stream `hidden [B, S, hc * H]`.
    pub fn forwardAdd(
        self: *PleLayer,
        g: *Graph,
        hidden: Array,
        ids_arr: Array,
        host_tokens: []const u32,
        slot_ids: []const u32,
        positions: []const u32,
        b: c_int,
        s: c_int,
    ) !Array {
        const bu: usize = @intCast(b);
        const su: usize = @intCast(s);
        const n_tok = bu * su;
        const n_heads: usize = self.hash.ngram_heads;

        const tok_buf = try gpa.alloc(u32, n_tok);
        defer gpa.free(tok_buf);
        try extractTokensHost(host_tokens, ids_arr, n_tok, tok_buf);

        const row_ids = try gpa.alloc(u64, n_tok * n_heads);
        defer gpa.free(row_ids);

        var slot_ptrs_buf: [64]*SlotState = undefined;
        if (bu > slot_ptrs_buf.len) return error.TooManyPleSlots;
        const slot_ptrs = slot_ptrs_buf[0..bu];

        for (0..bu) |bi| {
            const sid: u32 = if (bi < slot_ids.len) slot_ids[bi] else @intCast(bi);
            const pos: u32 = if (bi < positions.len) positions[bi] else 0;
            const st = try self.getOrResetSlot(g, sid, pos);
            slot_ptrs[bi] = st;
            if (su > 1 and su <= st.snap_tokens.len) {
                st.clearSnap();
                st.snap_start_pos = pos;
                st.snap_len = @intCast(su);
                st.snap_prev = st.prev;
                @memcpy(st.snap_tokens[0..su], tok_buf[bi * su ..][0..su]);
                st.snap_valid = true;
            } else {
                st.clearSnap();
            }
            try computeNgramIds(
                &self.hash,
                &st.prev,
                tok_buf[bi * su ..][0..su],
                row_ids[bi * su * n_heads ..][0 .. su * n_heads],
            );
            st.next_pos = pos + @as(u32, @intCast(su));
        }

        var sub = g.scope();
        defer sub.deinit();

        const raw_emb: Array = switch (self.table) {
            .sharded_pread => |*tbl| try tbl.gather(&sub, row_ids, self.hash.head_dim, self.act),
            .in_memory => |tbl_arr| blk: {
                const idx_i32 = try gpa.alloc(i32, row_ids.len);
                defer gpa.free(idx_i32);
                const max_rows: u64 = @intCast(ops.shape(tbl_arr)[0]);
                for (row_ids, idx_i32) |rid, *dst| dst.* = @intCast(rid % max_rows);
                const idx_arr = try sub.fromSlice(i32, idx_i32, &.{@intCast(row_ids.len)});
                const taken = try sub.take(tbl_arr, idx_arr, 0);
                break :blk if (ops.dtype(taken) == self.act) taken else try sub.astype(taken, self.act);
            },
            .none => return hidden,
        };

        const ple_dim: c_int = @intCast(n_heads * self.hash.head_dim);
        const emb = try sub.reshape(raw_emb, &.{ b, s, ple_dim });

        const hc = self.hc_count;
        const H = self.hidden_size;
        const hc_h = hc * H;

        const key_flat = try groupedRmsNorm(&sub, try self.key_proj.forward(&sub, emb), self.norm_key, b, s, hc, H, self.eps);
        const key4 = try sub.reshape(key_flat, &.{ b, s, hc, H });
        const value = try self.value_proj.forward(&sub, emb);
        const query_flat = try groupedRmsNorm(&sub, hidden, self.norm_query, b, s, hc, H, self.eps);
        const query4 = try sub.reshape(query_flat, &.{ b, s, hc, H });

        // gate = sum(f32(key) * f32(query), axis=-1, keepdims=true) / sqrt(H)
        const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
        const dot = try sub.sum(try sub.mul(try sub.astype(key4, .float32), try sub.astype(query4, .float32)), -1, true);
        const gate_raw = try sub.mulScalar(dot, inv_sqrt_h);

        // gate = sqrt(max(|gate_raw|, 1e-6)) * sign(gate_raw)
        const eps_s = try sub.scalar(1e-6, .float32);
        const mag = try sub.sqrt(try sub.maximum(try sub.abs(gate_raw), eps_s));
        const sgn = try sub.call(mlx.mlx_sign, .{gate_raw});
        const gate = try sub.mul(mag, sgn);

        // gated = (value[..., None, :].f32 * sigmoid(gate)).astype(act).reshape(B, S, hc*H)
        const val4 = try sub.astype(try sub.reshape(value, &.{ b, s, 1, H }), .float32);
        const gated4 = try sub.mul(val4, try sub.sigmoid(gate));
        const gated = try sub.reshape(try sub.astype(gated4, ops.dtype(hidden)), &.{ b, s, hc_h });

        // Dilated depthwise causal conv1d over norm_conv(gated)
        const conv_in = try groupedRmsNorm(&sub, gated, self.norm_conv, b, s, hc, H, self.eps);
        const cslen = self.conv_state_len;

        // Build [B, cslen, hc_h] previous conv state across slots
        var state_parts: [64]Array = undefined;
        for (0..bu) |bi| {
            if (slot_ptrs[bi].conv_state.ctx != null) {
                state_parts[bi] = slot_ptrs[bi].conv_state;
            } else {
                state_parts[bi] = try sub.zeros(&.{ 1, cslen, hc_h }, ops.dtype(conv_in));
            }
        }
        const prev_state = if (bu == 1) state_parts[0] else try sub.concat(state_parts[0..bu], 0);
        const window = try sub.concat(&.{ prev_state, conv_in }, 1);
        const win_len: c_int = cslen + s;
        const new_state_all = try sub.sliceAxis(window, 1, win_len - cslen, win_len);

        // Persist updated conv state per slot (+ snapshot conv window on verify-width calls)
        for (0..bu) |bi| {
            const bi_c: c_int = @intCast(bi);
            if (slot_ptrs[bi].snap_valid) {
                const win_b = if (bu == 1) window else try sub.sliceAxis(window, 0, bi_c, bi_c + 1);
                const owned_win = try arr_util.materializedOwnedCopy(g.s, win_b);
                if (slot_ptrs[bi].snap_conv_window.ctx != null) _ = mlx.mlx_array_free(slot_ptrs[bi].snap_conv_window);
                slot_ptrs[bi].snap_conv_window = owned_win;
            }
            const slice_b = if (bu == 1) new_state_all else try sub.sliceAxis(new_state_all, 0, bi_c, bi_c + 1);
            const owned_st = try arr_util.materializedOwnedCopy(g.s, slice_b);
            if (s > 1) try mlx.check(mlx.mlx_array_eval(owned_st));
            if (slot_ptrs[bi].conv_state.ctx != null) _ = mlx.mlx_array_free(slot_ptrs[bi].conv_state);
            slot_ptrs[bi].conv_state = owned_st;
        }

        const conv_raw = try sub.conv1d(window, self.conv_w, 1, 0, self.conv_dilation, hc_h);
        const conv_sh = ops.shape(conv_raw);
        const conv_tail = if (conv_sh[1] == s) conv_raw else try sub.sliceAxis(conv_raw, 1, conv_sh[1] - s, conv_sh[1]);
        const conv_out = try sub.silu(conv_tail);

        const ple_delta = try sub.add(gated, conv_out);
        return g.keep(try sub.add(hidden, ple_delta));
    }
};

// ── Unit tests (MLX-free) ──

const testing = std.testing;

test "ple hash: SplitMix64 multipliers and prime layout match Qwen4-35B-A3B config" {
    const c: config.Config = .{
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .ple_layer_phys = 1,
        .ple_embed_dim = 2048,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ngram_vocab_size_base = 10_000_000,
        .make_ngram_vocab_size_divisible_by = 512,
        .seed = 1234,
        .ngram_eos_id = 248044,
    };
    const h = buildDefaultHash(&c, 0);
    try testing.expectEqual(@as(u32, 16), h.ngram_heads);
    try testing.expectEqual(@as(u32, 128), h.head_dim);
    // First prime >= 10,000,000 is 10,000,019
    try testing.expectEqual(@as(i64, 10_000_019), h.vocab_sizes[0]);
    try testing.expectEqual(@as(i64, 0), h.vocab_offsets[0]);
    try testing.expectEqual(@as(i64, 10_000_019), h.vocab_offsets[1]);
    // 128 shards * 1,250,028 rows = 160,003,584 total rows (divisible by 512)
    try testing.expectEqual(@as(u64, 160_003_584), h.total_rows);

    var prev: [MAX_NGRAM_SIZE]u32 = @splat(c.ngram_eos_id);
    var ids: [2 * 16]u64 = undefined;
    try computeNgramIds(&h, &prev, &.{ 100, 200 }, &ids);
    try testing.expectEqual(@as(u32, 100), prev[0]);
    try testing.expectEqual(@as(u32, 200), prev[1]);
    for (ids) |id| try testing.expect(id < h.total_rows);
}
