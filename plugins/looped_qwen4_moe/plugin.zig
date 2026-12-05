//! Looped Qwen4-35B-A3B MoE (`qwen4_moe` / `qwen4_exp`) standalone outside plugin (`liblooped_qwen4_moe.dylib`)
//! for `mlx-serve v26.12.1+`.
//!
//! Architecture:
//!   - 4-stream Hyper-Connections (`GatedResidual`: `GroupedRMSNorm` + low-rank SiLU/Sigmoid read + 2*sigmoid write)
//!   - Hybrid 3:1 `GatedDeltaNet` (`sigmoid_gate = true`) + Gated `QSA` Full Attention (partial RoPE + optional `QSAIndexer`)
//!   - 256-expert Top-8 `SparseMoeBlock` + gated `SharedExpert` (`kit.bases.blocks.moe`)
//!   - On-demand POSIX `pread` 5-bit/8-bit `PLELayer` @ L1 (`WeightHooks.keep_key` skips 14.1 GB PLE shards!)
//!   - v4 Open-Channel recurrent core (`L12..27`, `T=1..4` passes): `HCWorkspaceEntry`, sparse `layer_tap`
//!     `HCCrossPassMixer` (`L15,19,23,27`), pre-folded BF16 LoRA (`Linear.lora_refs` on GDN, Attn, MoE router,
//!     SharedExpert, and Early Coda `L28..31`), and per-stream `LoopCD-Hidden` with per-slot `AUTO_THAI_OMEGA` gate.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const common = kit.abi.common;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const arr_util = kit.mlx_array;
const run_mod = kit.bases.run;
const gdn = kit.bases.blocks.gdn;
const moe = kit.bases.blocks.moe;

pub const config = @import("config.zig");
pub const ple = @import("ple.zig");

pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "looped_qwen4_moe",
    .kind = .model,
    .claims = &config.model_types,
    .options = &.{
        .{
            .name = "LOOPED_QWEN4_MOE_NUM_PASSES",
            .kind = .number,
            .default = "",
            .help = "Override recurrent core passes T (1..4); empty uses config.json looped_qwen.num_passes",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_CD_OMEGA",
            .kind = .number,
            .default = "",
            .help = "Override LoopCD-Hidden weight omega (default 0.15; 0 disables LoopCD)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_CD_REF",
            .kind = .text,
            .default = "",
            .help = "Override LoopCD-Hidden reference pass ('first' or 'prev')",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_AUTO_THAI_OMEGA",
            .kind = .number,
            .default = "1",
            .help = "Auto-drop LoopCD omega to 0.0 on Thai prompts (1=on, 0=off)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_EXTRA_LORA_SCALE",
            .kind = .number,
            .default = "1.0",
            .help = "Scale for optional SVD-merged HF trunk LoRA (extra_svd_lora.safetensors; 0 disables)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_LM_HEAD_LORA_SCALE",
            .kind = .number,
            .default = "1.0",
            .help = "Scale for optional lm_head Multilingual-Fix LoRA (extra_svd_lora.safetensors; 0 disables)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_STEERING_SCALE",
            .kind = .number,
            .default = "1.0",
            .help = "Scale for optional per-layer residual steering/ablation vectors (steering_vectors.safetensors)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_DFLASH_TAP_MODE",
            .kind = .number,
            .default = "1",
            .help = "DFlash2 4-stream->1-stream tap contraction mode (0=post final_hc, 1=post next_attn_hc, 2=post mean, 3=post sum, 4=post stream0, 5=pre attn_hc, 6=pre mean, 7=pre final_hc, 8=pre sum, 9=post norm_mean)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_DYNAMIC_T",
            .kind = .number,
            .default = "0",
            .help = "Dynamic T1<->T_max per-slot pass routing (0=static, 1=smart auto, 2=think-tag strict, 3=code/math only)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_DYNAMIC_T_MIN_TOKENS",
            .kind = .number,
            .default = "64",
            .help = "Prompt token threshold for promoting open-think prompts from T1 to T2 in dynamic mode 1",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_DYNAMIC_LORA",
            .kind = .number,
            .default = "0",
            .help = "Dynamic per-slot LoRA routing (0=static, 1=smart T1/T2 auto + fused restore, 2=Thai-routed trunk, 3=Thai-only full)",
        },
        .{
            .name = "LOOPED_QWEN4_MOE_CODE_LORA_SCALE",
            .kind = .number,
            .default = "1.0",
            .help = "Scale for optional code-specialist SVD trunk LoRA (extra_svd_lora_code.safetensors; 0 disables)",
        },
    },
};

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = &config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .release_slot = &releaseSlot,
    .cache = &.{ .layout = &config.layout },
    .spec = &.{ .trunk_weight = &trunkWeight },
    .weights = &.{ .keep_key = &keepKey, .resident_bytes = &residentBytes },
};

const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;
const Array = ops.Array;
const Graph = ops.Graph;
const Linear = kit.bases.kda_hybrid.trunk.Linear;
const Joined = @FieldType(gdn.Gdn.Weights, "in");
const QuantMode = @FieldType(Linear, "mode");
const QuantParams = @FieldType(moe.Bank, "qp");
const Run = run_mod.Run;
const Ctx = @typeInfo(@TypeOf(Run.ctx)).@"fn".return_type.?;
const Shared = @typeInfo(@FieldType(Ctx, "shared")).pointer.child;
const Memo = @typeInfo(@typeInfo(@FieldType(Ctx, "memo")).optional.child).pointer.child;

const fuseRowGroup = kit.blocks.linear.fused_rows.fuseRowGroup;
const FUSED_ROWS_MAX_M = kit.blocks.linear.fused_rows.FUSED_ROWS_MAX_M;
const residual_norm = kit.blocks.norms.residual_norm;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const attn256 = kit.blocks.attention.attn256;
const sdpa = kit.blocks.attention.sdpa;
const gates = kit.blocks.attention.gates;

const MAX_LANES: usize = 32;

// Verified Top-64 Thai-script Qwen4 token IDs (50/50 Thai recall, 0/50 Code false-positives).
const THAI_TOKENS = [_]u32{
    18064,  19236,  19571,  21596,  22216,  22547,  24400,  25443,
    27399,  29444,  29779,  30739,  34469,  34694,  35982,  38534,
    38991,  45596,  46054,  46244,  46513,  49911,  53900,  56049,
    57862,  62551,  64020,  80665,  92175,  148305, 148315, 148332,
    148345, 148349, 148359, 148372, 148374, 148410, 148429, 148433,
    148442, 148492, 148495, 148555, 148582, 148620, 148760, 148765,
    148790, 148944, 148947, 148955, 149838, 149869, 149874, 150328,
    150555, 150797, 151163, 151776, 151999, 156632, 160602, 204892,
};

fn isThaiToken(id: u32) bool {
    var lo: usize = 0;
    var hi: usize = THAI_TOKENS.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = THAI_TOKENS[mid];
        if (id == v) return true;
        if (id < v) hi = mid else lo = mid + 1;
    }
    return false;
}

fn hasThaiTokens(tokens: []const u32) bool {
    for (tokens) |t| {
        if (isThaiToken(t)) return true;
    }
    return false;
}

const TOK_TOOL_CALL: u32 = 248058;
const TOK_THINK_OPEN: u32 = 248068;
const TOK_THINK_CLOSE: u32 = 248069;

/// Sorted Qwen4 tiktoken IDs signaling code / algorithm / formal math reasoning cues.
const HARD_CUE_IDS = [_]u32{
    397, // "->"
    410, // "=="
    460, // " return"
    464, // "import"
    523, // " class"
    671, // "return"
    687, // " def"
    709, // " function"
    727, // "def"
    1005, // "class"
    1120, // " import"
    1628, // "function"
    9834, // " python"
    11767, // " algorithm"
    12305, // "python"
    12654, // " Python"
    19086, // "algorithm"
    29292, // "Python"
    71093, // "```"
    167507, // "โจทย์"
    215555, // "คำนวณ"
    222735, // "พิสูจน์"
    TOK_TOOL_CALL,
};

fn isHardCueToken(tok: u32) bool {
    var lo: usize = 0;
    var hi: usize = HARD_CUE_IDS.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = HARD_CUE_IDS[mid];
        if (v == tok) return true;
        if (v < tok) lo = mid + 1 else hi = mid;
    }
    return false;
}

fn hasHardCueTokens(tokens: []const u32) bool {
    for (tokens) |tok| {
        if (isHardCueToken(tok)) return true;
    }
    return false;
}

/// True when the prompt ends with a closed `</think>` block (`enable_thinking=false` in Qwen4 chat template).
fn hasClosedThinkTail(tokens: []const u32) bool {
    if (tokens.len == 0) return false;
    const start = if (tokens.len > 10) tokens.len - 10 else 0;
    var saw_close = false;
    for (tokens[start..]) |tok| {
        if (tok == TOK_THINK_CLOSE) saw_close = true;
        if (tok == TOK_THINK_OPEN) saw_close = false;
    }
    return saw_close;
}

/// True when `tokens` ends with the chat template generation prompt (`<think>` or `</think>` in tail).
/// Shared header chunks (e.g. 4-token `<|im_start|>user\n` prefix-cache chunks) return false so they
/// stay in full T=T_max mode and populate extra-pass KV/SSM checkpoints for all subsequent requests.
fn hasPromptTailThinkTag(tokens: []const u32) bool {
    if (tokens.len == 0) return false;
    const start = if (tokens.len > 10) tokens.len - 10 else 0;
    for (tokens[start..]) |tok| {
        if (tok == TOK_THINK_OPEN or tok == TOK_THINK_CLOSE) return true;
    }
    return false;
}

/// Decide per-slot whether to execute recurrent extra passes (`true` = T=2..T_max, `false` = T=1 fast exit).
fn decideUseExtraPasses(mode: u8, min_tokens: u32, tokens: []const u32, total_prompt_pos: u32) bool {
    return switch (mode) {
        0 => true,
        1 => blk: {
            if (hasClosedThinkTail(tokens)) break :blk false;
            if (total_prompt_pos >= min_tokens) break :blk true;
            break :blk hasHardCueTokens(tokens);
        },
        2 => !hasClosedThinkTail(tokens),
        3 => !hasClosedThinkTail(tokens) and hasHardCueTokens(tokens),
        else => true,
    };
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

// ── WeightHooks: skip 14.1 GB PLE shards & vision tower ──

pub fn keepKey(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    const k = key.slice();
    if (std.mem.indexOf(u8, k, "ngram_embedding.shards.") != null) return false;
    if (std.mem.indexOf(u8, k, "vision_tower.") != null) return false;
    if (std.mem.indexOf(u8, k, "model.visual.") != null) return false;
    if (std.mem.startsWith(u8, k, "visual.")) return false;
    if (std.mem.startsWith(u8, k, "mtp.") or std.mem.indexOf(u8, k, ".mtp.") != null) return false;
    return true;
}

pub fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    const c = config.of(p);
    var skipped: u64 = 0;
    if (c.ple_layer_phys >= 0) {
        // Probe sharded PLE disk footprint so admission reflects actual resident RAM (~25 GB instead of ~40 GB).
        for ([_][]const u8{ "language_model.model", "model" }) |pfx| {
            const head_dim: u32 = if (c.ngram_size > 1 and c.heads_per_ngram > 0)
                c.ple_embed_dim / ((c.ngram_size - 1) * c.heads_per_ngram)
            else
                128;
            if (ple.openShardedTable(
                model_dir.slice(),
                pfx,
                @intCast(c.ple_layer_phys),
                head_dim,
                c.split_ngram_parts,
                c.quant.bits,
                c.quant.group_size,
            ) catch null) |tbl_val| {
                var tbl = tbl_val;
                skipped = tbl.total_disk_bytes;
                tbl.deinit();
                break;
            }
        }
    }
    var extra: u64 = 0;
    if (c.loop.num_passes > 1) {
        const io = std.Io.Threaded.global_single_threaded.io();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        for ([_][]const u8{ "loop_adapter_mlx.safetensors", "loop_adapter.safetensors" }) |fname| {
            if (std.fmt.bufPrint(&buf, "{s}/{s}", .{ model_dir.slice(), fname })) |path| {
                if (std.Io.Dir.cwd().statFile(io, path, .{})) |st| {
                    extra = st.size * 2;
                    break;
                } else |_| {}
            } else |_| {}
        }
    }
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.fmt.bufPrint(&buf, "{s}/extra_svd_lora.safetensors", .{model_dir.slice()})) |path| {
            if (std.Io.Dir.cwd().statFile(io, path, .{})) |st| {
                extra += st.size;
            } else |_| {}
        } else |_| {}
    }
    const base_resident = if (shards > skipped) shards - skipped else shards;
    out.* = base_resident + extra;
    return .ok;
}

// ── Building blocks: Embedding, GroupedRMSNorm, GatedResidual (4-stream HC), QSA Attention, MoE ──

const TableEmbed = struct {
    pub const Weights = struct {
        table: Linear,
        hidden: c_int,
        act: mlx.mlx_dtype,
    };

    pub fn forward(w: *const Weights, c: *Ctx, ids: Array) !Array {
        const g = c.g;
        const sh = ops.shape(ids);
        const flat = try g.reshape(ids, &.{sh[0] * sh[1]});
        var sub = g.scope();
        defer sub.deinit();
        const taken = try sub.take(w.table.w, flat, 0);
        const rows = if (w.table.s.ctx == null)
            try g.keep(if (ops.dtype(taken) == w.act) taken else try sub.astype(taken, w.act))
        else blk: {
            const ts = try sub.take(w.table.s, flat, 0);
            const tb = if (w.table.b.ctx != null) try sub.take(w.table.b, flat, 0) else Array{};
            const dq_opt: mlx.mlx_optional_dtype = .{ .value = w.act, .has_value = true };
            const dq = try sub.call(mlx.mlx_dequantize, .{
                taken,
                ts,
                tb,
                mlx.mlx_optional_int.some(@intCast(w.table.group_size)),
                mlx.mlx_optional_int.some(@intCast(w.table.bits)),
                w.table.mode.cstr(),
                Array{},
                dq_opt,
            });
            break :blk try g.keep(if (ops.dtype(dq) == w.act) dq else try sub.astype(dq, w.act));
        };
        return g.reshape(rows, &.{ sh[0], sh[1], w.hidden });
    }
};

fn groupedRmsNorm(g: *Graph, x: Array, w_hc_h: Array, b: c_int, s: c_int, hc: c_int, h: c_int, eps: f32) !Array {
    var sub = g.scope();
    defer sub.deinit();
    const x4 = try sub.reshape(x, &.{ b, s, hc, h });
    const normed = try sub.rmsNorm(x4, Array{}, eps);
    const w_cast = if (ops.dtype(w_hc_h) == ops.dtype(normed)) w_hc_h else try sub.astype(w_hc_h, ops.dtype(normed));
    return g.keep(try sub.reshape(try sub.mul(normed, w_cast), &.{ b, s, hc * h }));
}

const HcGate = struct {
    hc_norm: Array, // [hc, H] 1-centered
    down: Linear, // [hc*H -> lowrank]
    up: Linear, // [lowrank -> hc*H]
    inject: Linear = .{}, // [hc*H -> hc] (null on final hyper_connection_mixer)

    const ReadOut = struct {
        mixed: Array, // [B, S, H]
        inj: Array, // [B, S, hc, 1] (or empty if inject is unset)
    };

    pub fn read(w: *const HcGate, g: *Graph, hyper: Array, b: c_int, s: c_int, hc: c_int, h: c_int, eps: f32) !ReadOut {
        var sub = g.scope();
        defer sub.deinit();
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc));
        const normed = try groupedRmsNorm(&sub, hyper, w.hc_norm, b, s, hc, h, eps);
        const down_out = try w.down.forward(&sub, normed);
        const mix_low = try sub.silu(try sub.mulScalar(down_out, inv_hc));
        const mix_up = try sub.sigmoid(try w.up.forward(&sub, mix_low));
        const mix4 = try sub.reshape(mix_up, &.{ b, s, hc, h });
        const norm4 = try sub.reshape(normed, &.{ b, s, hc, h });
        const mixed = try g.keep(try sub.mean(try sub.mul(mix4, norm4), 2, false));
        if (w.inject.w.ctx == null) {
            return .{ .mixed = mixed, .inj = .{} };
        }
        const logits = try w.inject.forward(&sub, normed);
        const inj_f32 = try sub.mulScalar(try sub.sigmoid(try sub.mulScalar(try sub.astype(logits, .float32), inv_hc)), 2.0);
        const inj_cast = try sub.astype(inj_f32, ops.dtype(hyper));
        const inj4 = try g.keep(try sub.reshape(inj_cast, &.{ b, s, hc, 1 }));
        return .{ .mixed = mixed, .inj = inj4 };
    }

    pub fn write(g: *Graph, hyper: Array, block_out: Array, inj4: Array, b: c_int, s: c_int, hc: c_int, h: c_int) !Array {
        var sub = g.scope();
        defer sub.deinit();
        const h4 = try sub.reshape(hyper, &.{ b, s, hc, h });
        const o4 = try sub.reshape(block_out, &.{ b, s, 1, h });
        const next4 = try sub.add(h4, try sub.mul(o4, inj4));
        return g.keep(try sub.reshape(next4, &.{ b, s, hc * h }));
    }
};

const AngleCache = struct {
    arr: Array = .{ .ctx = null },
    offset: c_int = 0,
    rd: c_int = 0,
    rows: c_int = 0,

    pub fn deinit(self: *AngleCache) void {
        if (self.arr.ctx != null) {
            _ = mlx.mlx_array_free(self.arr);
            self.* = .{};
        }
    }

    pub fn rowsFor(self: *AngleCache, s: ops.Stream, rd: c_int, base: f32, offset: c_int, rows: c_int) !Array {
        if (self.arr.ctx != null and self.offset == offset and self.rd == rd and self.rows == rows) return self.arr;
        if (self.arr.ctx != null) _ = mlx.mlx_array_free(self.arr);
        self.arr = .{ .ctx = null };
        self.arr = try qk_norm_rope.ropeAngleRows(s, rd, mlx.mlx_optional_float.some(base), .{ .ctx = null }, offset, rows, gpa, 1.0, 1.0);
        self.offset = offset;
        self.rd = rd;
        self.rows = rows;
        return self.arr;
    }
};

// ── Per-slot QSA Indexer state (exact sparse block selection past `indexer_budget = 2048`) ──

const QsaLayerState = struct {
    raw_keys: Array = .{}, // [1, len, idx_hd]
    pooled: Array = .{}, // [1, nb, idx_hd]
    pooled_len: usize = 0,
    kv_len: usize = 0,

    pub fn deinit(self: *QsaLayerState) void {
        if (self.raw_keys.ctx != null) _ = mlx.mlx_array_free(self.raw_keys);
        if (self.pooled.ctx != null) _ = mlx.mlx_array_free(self.pooled);
        self.* = .{};
    }
};

const SlotRuntime = struct {
    is_thai: bool = false,
    is_direct: bool = false,
    saw_hard_cue: bool = false,
    use_extra_passes: bool = true,
    use_trunk_lora: bool = true,
    use_code_lora: bool = false,
    use_lm_head_lora: bool = true,
    t_decided: bool = false,
    qsa: std.AutoHashMapUnmanaged(u32, QsaLayerState) = .empty,

    pub fn resetQsa(self: *SlotRuntime) void {
        var it = self.qsa.iterator();
        while (it.next()) |e| e.value_ptr.deinit();
        self.qsa.clearRetainingCapacity();
    }

    pub fn deinit(self: *SlotRuntime) void {
        self.resetQsa();
        self.qsa.deinit(gpa);
    }
};

const QsaIndexer = struct {
    qk_proj: Linear = .{},
    q_norm: Array = .{},
    k_norm: Array = .{},
    n_heads: c_int = 4,
    head_dim: c_int = 128,
    budget: c_int = 2048,
    ratio: c_int = 4,
    rope_dims: c_int = 64,
    rope_base: f32 = 10_000_000.0,
    eps: f32 = 1e-6,

    fn enabled(self: *const QsaIndexer) bool {
        return self.qk_proj.w.ctx != null and self.budget > 0 and self.ratio > 0;
    }

    fn applyPartialRope4d(g: *Graph, x: Array, rd: c_int, base: f32, offset: c_int) !Array {
        // x: [B, H, S, D]
        const base_opt = mlx.mlx_optional_float.some(base);
        const none = Array{ .ctx = null };
        return g.call(mlx.mlx_fast_rope, .{ x, rd, false, base_opt, @as(f32, 1.0), offset, none });
    }

    /// Updates slot's indexer key cache and returns `[1, 1, S, total]` additive f32 mask (0 / -1e9)
    /// when `total / ratio > budget / ratio`, else null (dense causal exact!).
    pub fn maskForSlot(
        self: *const QsaIndexer,
        g: *Graph,
        x_slot: Array, // [1, S, H]
        st: *QsaLayerState,
        kv_start: c_int,
        s: c_int,
    ) !?Array {
        if (!self.enabled()) return null;
        const total_i: c_int = kv_start + s;
        const total: usize = @intCast(total_i);
        const ratio_u: usize = @intCast(self.ratio);
        const block_topk: usize = @max(1, @as(usize, @intCast(self.budget)) / ratio_u);
        const last_nb: usize = total / ratio_u;

        var sub = g.scope();
        defer sub.deinit();

        const qk = try self.qk_proj.forward(&sub, x_slot); // [1, S, (n_heads + 1) * hd]
        const q_dim: c_int = self.n_heads * self.head_dim;
        const q_raw = try sub.sliceAxis(qk, 2, 0, q_dim);
        const k_raw = try sub.sliceAxis(qk, 2, q_dim, q_dim + self.head_dim); // [1, S, hd]

        // Align raw_keys to exact length `kv_start` (handles prefix-cache jumps AND verify rollbacks!)
        const kv_start_u: usize = @intCast(kv_start);
        const new_raw = if (kv_start_u == 0) k_raw else blk: {
            if (st.raw_keys.ctx != null and st.kv_len >= kv_start_u) {
                const cur = if (st.kv_len == kv_start_u)
                    st.raw_keys
                else
                    try sub.sliceAxis(st.raw_keys, 1, 0, kv_start);
                break :blk try sub.concat(&.{ cur, k_raw }, 1);
            } else if (st.raw_keys.ctx != null and st.kv_len > 0) {
                const gap: c_int = @intCast(kv_start_u - st.kv_len);
                const pad = try sub.zeros(&.{ 1, gap, self.head_dim }, ops.dtype(k_raw));
                break :blk try sub.concat(&.{ st.raw_keys, pad, k_raw }, 1);
            } else {
                const pad = try sub.zeros(&.{ 1, kv_start, self.head_dim }, ops.dtype(k_raw));
                break :blk try sub.concat(&.{ pad, k_raw }, 1);
            }
        };
        const owned_raw = try arr_util.materializedOwnedCopy(g.s, new_raw);
        if (st.raw_keys.ctx != null) _ = mlx.mlx_array_free(st.raw_keys);
        st.raw_keys = owned_raw;
        st.kv_len = total;

        const nb_old: usize = if (st.pooled.ctx != null) @min(st.pooled_len, kv_start_u / ratio_u) else 0;
        if (last_nb > nb_old) {
            const fresh_start: c_int = @intCast(nb_old * ratio_u);
            const fresh_end: c_int = @intCast(last_nb * ratio_u);
            const nb_new: c_int = @intCast(last_nb - nb_old);
            const fresh = try sub.sliceAxis(st.raw_keys, 1, fresh_start, fresh_end);
            const fresh4 = try sub.reshape(fresh, &.{ 1, nb_new, self.ratio, self.head_dim });
            const mean3 = try sub.astype(try sub.mean(try sub.astype(fresh4, .float32), 2, false), ops.dtype(fresh));
            const normed_p = try sub.rmsNorm(mean3, self.k_norm, self.eps); // [1, nb_new, hd]
            // Rotate pooled block i at position i * ratio (via [1, 1, nb_new, hd] with stride?
            // Note: each pooled block's position is block_idx * ratio, NOT contiguous!
            // Build explicit cos/sin for positions [nb_old*ratio, (nb_old+1)*ratio, ...].)
            const pos_buf = try gpa.alloc(i32, @intCast(nb_new));
            defer gpa.free(pos_buf);
            for (0..@as(usize, @intCast(nb_new))) |bi| {
                pos_buf[bi] = @intCast((nb_old + bi) * ratio_u);
            }
            const roped_p = try applyStridedPartialRope(&sub, normed_p, pos_buf, self.rope_dims, self.rope_base);
            const merged_p = if (st.pooled.ctx != null and nb_old > 0) blk: {
                const prev_p = if (st.pooled_len == nb_old)
                    st.pooled
                else
                    try sub.sliceAxis(st.pooled, 1, 0, @intCast(nb_old));
                break :blk try sub.concat(&.{ prev_p, roped_p }, 1);
            } else roped_p;
            const owned_p = try arr_util.materializedOwnedCopy(g.s, merged_p);
            if (st.pooled.ctx != null) _ = mlx.mlx_array_free(st.pooled);
            st.pooled = owned_p;
            st.pooled_len = last_nb;
        }

        if (last_nb <= block_topk) return null;

        // Compute scores [1, S, n_heads, nb] -> ReLU sum / sqrt(hd) -> [S, nb] on host for exact deterministic top-k!
        const q4 = try sub.reshape(q_raw, &.{ 1, s, self.n_heads, self.head_dim });
        const q_normed = try sub.rmsNorm(q4, self.q_norm, self.eps);
        const perm_q = [_]c_int{ 0, 2, 1, 3 };
        const q_rot_t = try applyPartialRope4d(&sub, try sub.transpose(q_normed, &perm_q), self.rope_dims, self.rope_base, kv_start);
        const q_rot = try sub.transpose(q_rot_t, &perm_q); // [1, S, n_heads, hd]

        const p_f32 = try sub.astype(try sub.sliceAxis(st.pooled, 1, 0, @intCast(last_nb)), .float32); // [1, nb, hd]
        const p_t = try sub.reshape(try sub.transpose(p_f32, &.{ 0, 2, 1 }), &.{ 1, 1, self.head_dim, @intCast(last_nb) });
        const sc_raw = try sub.matmul(try sub.astype(q_rot, .float32), p_t); // [1, S, H, nb]
        const zero_s = try sub.scalar(0.0, .float32);
        const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
        const scores = try sub.mulScalar(try sub.sum(try sub.maximum(sc_raw, zero_s), 2, false), inv_sqrt); // [1, S, nb]
        const scores_c = try sub.contiguous(scores);
        try mlx.check(mlx.mlx_array_eval(scores_c));
        const sc_ptr = mlx.mlx_array_data_float32(scores_c) orelse return null;

        const su: usize = @intCast(s);
        const mask_buf = try gpa.alloc(f32, su * total);
        defer gpa.free(mask_buf);
        const neg_inf: f32 = -1.0e9;
        @memset(mask_buf, neg_inf);

        const Entry = struct { score: f32, idx: usize };
        const items = try gpa.alloc(Entry, last_nb);
        defer gpa.free(items);

        for (0..su) |qi| {
            const qpos: usize = @as(usize, @intCast(kv_start)) + qi;
            const nb_q: usize = (qpos + 1) / ratio_u;
            const k_eff: usize = @min(block_topk, nb_q);
            const row = mask_buf[qi * total ..][0..total];
            const srow = sc_ptr[qi * last_nb ..][0..last_nb];
            for (0..nb_q) |bi| items[bi] = .{ .score = srow[bi], .idx = bi };
            std.mem.sort(Entry, items[0..nb_q], {}, struct {
                fn lessThan(_: void, a: Entry, b: Entry) bool {
                    if (a.score != b.score) return a.score > b.score;
                    return a.idx < b.idx; // deterministic lowest-block-id tie break
                }
            }.lessThan);
            for (0..k_eff) |ki| {
                const start_t = items[ki].idx * ratio_u;
                const end_t = @min(start_t + ratio_u, qpos + 1);
                for (start_t..end_t) |ti| row[ti] = 0.0;
            }
            // Tail tokens from nb_q * ratio up to qpos inclusive are always visible
            const tail_start = nb_q * ratio_u;
            for (tail_start..@min(qpos + 1, total)) |ti| row[ti] = 0.0;
        }

        const mask_arr = try sub.fromSlice(f32, mask_buf, &.{ 1, 1, s, total_i });
        return try g.keep(try sub.astype(mask_arr, ops.dtype(x_slot)));
    }
};

fn applyStridedPartialRope(g: *Graph, x_3d: Array, positions: []const i32, rd: c_int, base: f32) !Array {
    // x_3d: [1, N, D]
    var sub = g.scope();
    defer sub.deinit();
    const n: usize = positions.len;
    const half: usize = @intCast(@divExact(rd, 2));
    const rdu: usize = @intCast(rd);
    const cos_buf = try gpa.alloc(f32, n * rdu);
    defer gpa.free(cos_buf);
    const sin_buf = try gpa.alloc(f32, n * rdu);
    defer gpa.free(sin_buf);
    const inv_f = try gpa.alloc(f32, half);
    defer gpa.free(inv_f);
    for (0..half) |i| {
        const exp: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rdu));
        inv_f[i] = @floatCast(1.0 / std.math.pow(f64, @as(f64, base), exp));
    }
    for (0..n) |row| {
        const p: f32 = @floatFromInt(positions[row]);
        for (0..half) |i| {
            const ang = p * inv_f[i];
            const c = @cos(ang);
            const s = @sin(ang);
            cos_buf[row * rdu + i] = c;
            cos_buf[row * rdu + half + i] = c;
            sin_buf[row * rdu + i] = s;
            sin_buf[row * rdu + half + i] = s;
        }
    }
    const cos_a = try sub.fromSlice(f32, cos_buf, &.{ 1, @intCast(n), rd });
    const sin_a = try sub.fromSlice(f32, sin_buf, &.{ 1, @intCast(n), rd });
    const d_total = ops.shape(x_3d)[2];
    const x_rope = try sub.astype(try sub.sliceAxis(x_3d, 2, 0, rd), .float32);
    const x1 = try sub.sliceAxis(x_rope, 2, 0, @intCast(half));
    const x2 = try sub.sliceAxis(x_rope, 2, @intCast(half), rd);
    const rot = try sub.concat(&.{ try sub.neg(x2), x1 }, -1);
    const out_rope = try sub.astype(try sub.add(try sub.mul(x_rope, cos_a), try sub.mul(rot, sin_a)), ops.dtype(x_3d));
    if (rd == d_total) return g.keep(out_rope);
    const x_pass = try sub.sliceAxis(x_3d, 2, rd, d_total);
    return g.keep(try sub.concat(&.{ out_rope, x_pass }, -1));
}

const GatedAttention = struct {
    const perm = [_]c_int{ 0, 2, 1, 3 };

    pub const Geo = struct {
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        rope_dims: c_int,
        rope_base: f32,
    };

    pub const Weights = struct {
        q: Linear,
        k: Linear,
        v: Linear,
        o: Linear,
        q_norm: Array,
        k_norm: Array,
        qkv: Joined = .{},
        indexer: QsaIndexer = .{},
        geo: Geo,
        angles: *AngleCache,
    };

    fn split2(g: *Graph, x: Array) ![2]Array {
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_split(&vec, x, 2, -1, g.s));
        if (mlx.mlx_vector_array_size(vec) != 2) return error.UnexpectedSplitCount;
        var out: [2]Array = undefined;
        for (&out, 0..) |*o, i| {
            var a = mlx.mlx_array_new();
            mlx.check(mlx.mlx_vector_array_get(&a, vec, i)) catch |e| {
                _ = mlx.mlx_array_free(a);
                return e;
            };
            o.* = try g.adopt(a);
        }
        return out;
    }

    fn ownOpt(g: *Graph, x: ?Array) !?Array {
        return if (x) |a| try g.adopt(a) else null;
    }

    pub fn forward(
        w: *const Weights,
        c: *Ctx,
        x: Array,
        slot_states: []?*SlotRuntime,
    ) !Array {
        const g = c.g;
        const geo = &w.geo;
        const is_batched = c.mode == .batched_rows;
        const b: c_int = if (is_batched) c.slots else 1;
        const s = c.rows;
        const h = geo.heads;
        const kvh = geo.kv_heads;
        const hd = geo.head_dim;
        const rd = geo.rope_dims;

        const joined = w.qkv.built() and b * s <= FUSED_ROWS_MAX_M;
        const all: Array = if (joined) try w.qkv.lin.forward(g, x) else .{};
        const q_proj = if (joined) try w.qkv.part(g, all, 0) else try w.q.forward(g, x);
        const halves = try split2(g, try g.reshape(q_proj, &.{ b, s, h, hd * 2 }));
        const queries = halves[0];
        const gate = halves[1];

        const k_proj = if (joined) try w.qkv.part(g, all, 1) else try w.k.forward(g, x);
        const v_proj = if (joined) try w.qkv.part(g, all, 2) else try w.v.forward(g, x);
        const k_r = try g.reshape(k_proj, &.{ b, s, kvh, hd });
        const v_r = try g.reshape(v_proj, &.{ b, s, kvh, hd });
        const v_t = try g.transpose(v_r, &perm);

        const off: c_int = @intCast(c.offset());
        var q_rope: ?Array = null;
        var k_rope: Array = undefined;
        const fusable = b == 1 and c.mrope == null and w.q_norm.ctx != null and w.k_norm.ctx != null and qk_norm_rope.qkNormRopeFusedEnabled();
        if (fusable and hd == 256 and s <= 32) blk: {
            const ang = w.angles.rowsFor(g.s, rd, geo.rope_base, off, s) catch break :blk;
            const none = Array{ .ctx = null };
            const r = (qk_norm_rope.fusedQkNormRope256(g.s, queries, k_r, none, w.q_norm, w.k_norm, none, ang, c.shared.eps_arr, h, kvh, s, rd) catch null) orelse break :blk;
            if (r[2].ctx != null) _ = mlx.mlx_array_free(r[2]);
            q_rope = g.adopt(r[0]) catch |e| {
                _ = mlx.mlx_array_free(r[1]);
                return e;
            };
            k_rope = try g.adopt(r[1]);
        }
        if (q_rope == null) {
            const q_t = try g.transpose(try g.rmsNorm(queries, w.q_norm, c.shared.eps), &perm);
            const k_t = try g.transpose(try g.rmsNorm(k_r, w.k_norm, c.shared.eps), &perm);
            if (is_batched) {
                if (c.positions.len > MAX_LANES) return error.TooManySlots;
                var off_buf: [MAX_LANES]i32 = undefined;
                for (c.positions, 0..) |p, i| off_buf[i] = @intCast(p);
                const offsets = try g.fromSlice(i32, off_buf[0..c.positions.len], &.{b});
                const base = mlx.mlx_optional_float.some(geo.rope_base);
                const none = Array{ .ctx = null };
                q_rope = try g.call(mlx.mlx_fast_rope_dynamic, .{ q_t, rd, false, base, @as(f32, 1.0), offsets, none });
                k_rope = try g.call(mlx.mlx_fast_rope_dynamic, .{ k_t, rd, false, base, @as(f32, 1.0), offsets, none });
            } else {
                const base = mlx.mlx_optional_float.some(geo.rope_base);
                const none = Array{ .ctx = null };
                q_rope = try g.call(mlx.mlx_fast_rope, .{ q_t, rd, false, base, @as(f32, 1.0), off, none });
                k_rope = try g.call(mlx.mlx_fast_rope, .{ k_t, rd, false, base, @as(f32, 1.0), off, none });
            }
        }
        const q = q_rope.?;

        const attn = if (is_batched)
            try batchedRead(w, c, x, q, k_rope, v_t, s, geo.scale, slot_states)
        else
            try soloRead(w, c, x, q, k_rope, v_t, off, s, geo.scale, if (slot_states.len > 0) slot_states[0] else null);

        var t = g.scope();
        defer t.deinit();
        const flat = [_]c_int{ b, s, h * hd };
        const attn_t = try t.transpose(attn, &perm);
        if (b * s <= residual_norm.add_norm_max_rows) {
            if (try ownOpt(&t, try gates.stridedSigmoidGateMul(t.s, attn_t, gate))) |gated| {
                return g.keep(try w.o.forward(&t, try t.reshape(gated, &flat)));
            }
        }
        return g.keep(try w.o.forward(&t, try t.reshape(try t.mul(attn_t, try t.sigmoid(gate)), &flat)));
    }

    fn soloRead(w: *const Weights, c: *Ctx, x: Array, q: Array, k: Array, v: Array, off: c_int, s: c_int, scale: f32, slot_rt: ?*SlotRuntime) !Array {
        const g = c.g;
        const co = try c.cacheOps();
        var view: abi.KvView = .{};
        const vd = co.append(c.cache(), c.layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = g.s.ctx }, &view);
        if (!vd.isOk()) return error.KvAppendFailed;
        defer co.release(&view);

        const vk: Array = .{ .ctx = view.k.ctx };
        const vv: Array = .{ .ctx = view.v.ctx };
        const none = Array{ .ctx = null };

        if (w.indexer.enabled()) {
            if (slot_rt) |rt| {
                const entry = try rt.qsa.getOrPut(gpa, c.layer);
                if (!entry.found_existing) entry.value_ptr.* = .{};
                if (try w.indexer.maskForSlot(g, x, entry.value_ptr, off, s)) |qsa_mask| {
                    return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, vk, vv, scale, "", qsa_mask, none, false });
                }
            }
        }

        if (s > 1) {
            if (try ownOpt(g, try attn256.fusedSdpa256Prefill(g.s, q, vk, vv, scale, 0))) |o| return o;
            if (try ownOpt(g, try sdpa.splitCausalSdpa(g.s, q, vk, vv, scale))) |o| return o;
            return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, vk, vv, scale, "causal", none, none, sdpa.sdpaForceFused(q, vk) });
        }
        return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, vk, vv, scale, "", none, none, false });
    }

    fn batchedRead(w: *const Weights, c: *Ctx, x: Array, q: Array, k: Array, v: Array, s: c_int, scale: f32, slot_states: []?*SlotRuntime) !Array {
        const g = c.g;
        const co = try c.cacheOps();
        const n = c.caches.len;
        if (n == 0 or n > MAX_LANES) return error.TooManySlots;
        const none = Array{ .ctx = null };
        const mode: [*:0]const u8 = if (s > 1) "causal" else "";
        var parts: [MAX_LANES]Array = undefined;
        for (c.caches, 0..) |hdl, i| {
            const idx: c_int = @intCast(i);
            const qs = try g.sliceAxis(q, 0, idx, idx + 1);
            const ks = try g.sliceAxis(k, 0, idx, idx + 1);
            const vs = try g.sliceAxis(v, 0, idx, idx + 1);
            var view: abi.KvView = .{};
            const vd = co.append(hdl, c.layer, .{ .ctx = ks.ctx }, .{ .ctx = vs.ctx }, 0, .{ .ctx = g.s.ctx }, &view);
            if (!vd.isOk()) return error.KvAppendFailed;
            defer co.release(&view);
            const vk: Array = .{ .ctx = view.k.ctx };
            const vv: Array = .{ .ctx = view.v.ctx };
            var qsa_mask: ?Array = null;
            if (w.indexer.enabled() and i < slot_states.len) {
                if (slot_states[i]) |rt| {
                    if (co.len(hdl, c.layer) > c.positions[i]) {
                        const entry = try rt.qsa.getOrPut(gpa, c.layer);
                        if (!entry.found_existing) entry.value_ptr.* = .{};
                        const xs = try g.sliceAxis(x, 0, idx, idx + 1);
                        const off: c_int = @intCast(c.positions[i]);
                        qsa_mask = try w.indexer.maskForSlot(g, xs, entry.value_ptr, off, s);
                    }
                }
            }
            if (qsa_mask) |qm| {
                parts[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qs, vk, vv, scale, "", qm, none, false });
            } else {
                parts[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qs, vk, vv, scale, mode, none, none, false });
            }
        }
        return g.concat(parts[0..n], 0);
    }
};

const Mixer = union(enum) {
    gdn: gdn.Gdn.Weights,
    attn: GatedAttention.Weights,

    pub fn forward(w: *const Mixer, c: *Ctx, x: Array, slot_states: []?*SlotRuntime) !Array {
        return switch (w.*) {
            .gdn => |*gd| gdn.Gdn.forward(gd, c, x),
            .attn => |*at| GatedAttention.forward(at, c, x, slot_states),
        };
    }
};

const LmHead = struct {
    pub const Weights = Linear;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const g = c.g;
        if (w.s.ctx != null) {
            const sdt = mlx.mlx_array_dtype(w.s);
            const x_in = if (sdt == .float16 and ops.dtype(x) != .float16) try g.astype(x, .float16) else x;
            const y = try w.forward(g, x_in);
            return if (ops.dtype(y) == .float16) g.astype(y, .bfloat16) else y;
        }
        var t = g.scope();
        defer t.deinit();
        const sh = ops.shape(w.w);
        var perm: [8]c_int = undefined;
        for (0..sh.len) |i| perm[i] = @intCast(i);
        perm[sh.len - 2] = @intCast(sh.len - 1);
        perm[sh.len - 1] = @intCast(sh.len - 2);
        var y = try t.matmul(x, try t.transpose(w.w, perm[0..sh.len]));
        for (w.lora_refs[0..w.lora_count]) |ref| {
            if (ref.scale == 0.0 or ref.at.ctx == null) continue;
            const dl = try t.matmul(try t.matmul(x, ref.at), ref.bt);
            y = try t.add(y, if (ref.scale == 1.0) dl else try t.mulScalar(dl, ref.scale));
        }
        return g.keep(y);
    }
};

const SteeringHook = struct {
    ablate_dir: Array = .{}, // [hc, H] F32 unit vector per stream (orthogonal projection removal)
    steer_delta: Array = .{}, // [hc, H] F32 additive steering vector
    scale: f32 = 1.0,

    pub fn active(self: *const SteeringHook) bool {
        return self.scale != 0.0 and (self.ablate_dir.ctx != null or self.steer_delta.ctx != null);
    }

    pub fn apply(self: *const SteeringHook, g: *Graph, h_in: Array, b: c_int, s: c_int, hc: c_int, h: c_int) !Array {
        var sub = g.scope();
        defer sub.deinit();
        const dt = ops.dtype(h_in);
        var h4 = try sub.reshape(try sub.astype(h_in, .float32), &.{ b, s, hc, h });
        if (self.ablate_dir.ctx != null) {
            const dot = try sub.sum(try sub.mul(h4, self.ablate_dir), -1, true);
            const proj = try sub.mul(dot, self.ablate_dir);
            h4 = try sub.sub(h4, if (self.scale == 1.0) proj else try sub.mulScalar(proj, self.scale));
        }
        if (self.steer_delta.ctx != null) {
            const add_v = if (self.scale == 1.0) self.steer_delta else try sub.mulScalar(self.steer_delta, self.scale);
            h4 = try sub.add(h4, add_v);
        }
        return g.keep(try sub.astype(try sub.reshape(h4, &.{ b, s, hc * h }), dt));
    }
};

const MoeLayer = struct {
    attn_hc: HcGate,
    mixer: Mixer,
    mlp_hc: HcGate,
    mlp: moe.Moe.Weights,
    has_ple: bool = false,
    steering: SteeringHook = .{},
};

const LoraBank = enum(u8) { trunk, code, lm_head };

const DynamicLoraHandle = struct {
    lin: *Linear,
    ref_idx: u8,
    base_scale: f32,
    bank: LoraBank,
};

const JoinedBackup = struct {
    mixer: *Mixer,
    saved_in: Joined = .{},
    saved_qkv: Joined = .{},
};

const LoraRouter = struct {
    handles: std.ArrayList(DynamicLoraHandle) = .empty,
    joined_backups: std.ArrayList(JoinedBackup) = .empty,
    trunk_active: bool = true,
    code_active: bool = false,
    lm_head_active: bool = true,
    has_code_bank: bool = false,
    initialized: bool = false,

    fn deinit(self: *LoraRouter) void {
        self.handles.deinit(gpa);
        self.joined_backups.deinit(gpa);
    }

    fn apply(self: *LoraRouter, want_trunk: bool, want_code: bool, want_lm_head: bool) void {
        if (self.handles.items.len == 0 and self.joined_backups.items.len == 0) return;
        const eff_code = want_code and self.has_code_bank;
        if (self.initialized and
            self.trunk_active == want_trunk and
            self.code_active == eff_code and
            self.lm_head_active == want_lm_head) return;
        self.initialized = true;
        self.trunk_active = want_trunk;
        self.code_active = eff_code;
        self.lm_head_active = want_lm_head;

        for (self.handles.items) |h| {
            const on = switch (h.bank) {
                .trunk => want_trunk,
                .code => eff_code,
                .lm_head => want_lm_head,
            };
            h.lin.lora_refs[h.ref_idx].scale = if (on) h.base_scale else 0.0;
        }
        const any_trunk_on = want_trunk or eff_code;
        for (self.joined_backups.items) |jb| {
            switch (jb.mixer.*) {
                .gdn => |*gd| {
                    if (jb.saved_in.built()) {
                        gd.in = if (any_trunk_on) .{} else jb.saved_in;
                    }
                },
                .attn => |*at| {
                    if (jb.saved_qkv.built()) {
                        at.qkv = if (any_trunk_on) .{} else jb.saved_qkv;
                    }
                },
            }
        }
    }
};

// ── v4 Open-Channel Recurrent 4-Stream WorkspaceEntry & CrossPassMixer ──

fn rmsMatchPerStreamF32(g: *Graph, src4: Array, ref4: Array) !Array {
    // src4, ref4: [B, S, hc, H] F32
    var sub = g.scope();
    defer sub.deinit();
    const eps = try sub.scalar(1e-6, .float32);
    const s_rms = try sub.sqrt(try sub.add(try sub.mean(try sub.mul(src4, src4), -1, true), eps));
    const r_rms = try sub.sqrt(try sub.add(try sub.mean(try sub.mul(ref4, ref4), -1, true), eps));
    return g.keep(try sub.mul(src4, try sub.div(r_rms, s_rms)));
}

const WorkspacePass = struct {
    gs_tanh: Array, // F32 [hc, H]
    gm_eff: Array, // F32 [hc, H] (already tanh-folded if delta_rms_match)
};

const HCWorkspaceEntry = struct {
    norm_s: Array, // F32 [hc, H] (1-centered)
    norm_a: Array, // F32 [hc, H] (1-centered)
    entry_a_t: Array, // BF16/F16 [2*hc*H, r]
    entry_b_t: Array, // BF16/F16 [r, hc*H]
    passes: []WorkspacePass,
    s_hat_rms_match: bool = true,
    delta_rms_match: bool = true,

    pub fn forward(ws: *const HCWorkspaceEntry, p_idx: usize, g: *Graph, anchor: Array, s_prev: Array, b: c_int, s: c_int, hc: c_int, h: c_int) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(anchor);
        const hc_h = hc * h;
        const af = try t.reshape(try t.astype(anchor, .float32), &.{ b, s, hc, h });
        const sf = try t.reshape(try t.astype(s_prev, .float32), &.{ b, s, hc, h });

        const ns = try t.mul(try t.rmsNorm(sf, Array{}, 1e-6), ws.norm_s);
        const na = try t.mul(try t.rmsNorm(af, Array{}, 1e-6), ws.norm_a);

        const s_hat = if (ws.s_hat_rms_match)
            try rmsMatchPerStreamF32(&t, ns, af)
        else blk: {
            const eps = try t.scalar(1e-6, .float32);
            const ref_rms = try t.sqrt(try t.add(try t.mean(try t.mul(af, af), -1, true), eps));
            break :blk try t.mul(ns, ref_rms);
        };

        const ns_flat = try t.reshape(ns, &.{ b, s, hc_h });
        const na_flat = try t.reshape(na, &.{ b, s, hc_h });
        const a_dt = ops.dtype(ws.entry_a_t);
        const cat = try t.astype(try t.concat(&.{ ns_flat, na_flat }, -1), a_dt);
        const delta_flat = try t.matmul(try t.matmul(cat, ws.entry_a_t), ws.entry_b_t);
        var delta4 = try t.reshape(try t.astype(delta_flat, .float32), &.{ b, s, hc, h });
        if (ws.delta_rms_match) {
            delta4 = try rmsMatchPerStreamF32(&t, delta4, af);
        }

        const ps = &ws.passes[p_idx];
        const out4 = try t.add(
            try t.add(af, try t.mul(ps.gs_tanh, try t.sub(s_hat, af))),
            try t.mul(ps.gm_eff, delta4),
        );
        return g.keep(try t.astype(try t.reshape(out4, &.{ b, s, hc_h }), dt));
    }
};

const HCCrossPassMixer = struct {
    norm: Array, // F32 [hc, H] (1-centered)
    mix_a_t: Array, // BF16/F16 [hc*H, r]
    mix_b_t: Array, // BF16/F16 [r, hc*H]
    one_plus_dk: Array, // F32 [hc, H] (already 1+tanh(dk) if delta_rms_match)
    gamma_eff: Array, // F32 [hc, H] (already tanh(g) if delta_rms_match)
    delta_rms_match: bool = true,

    pub fn forward(m: *const HCCrossPassMixer, g: *Graph, x: Array, m_src: Array, b: c_int, s: c_int, hc: c_int, h: c_int) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(x);
        const hc_h = hc * h;
        const m4 = try t.reshape(try t.astype(m_src, .float32), &.{ b, s, hc, h });
        const u_norm4 = try t.mul(try t.rmsNorm(m4, Array{}, 1e-6), m.norm);
        const u_flat = try t.astype(try t.reshape(u_norm4, &.{ b, s, hc_h }), ops.dtype(m.mix_a_t));
        const delta_flat = try t.matmul(try t.matmul(u_flat, m.mix_a_t), m.mix_b_t);
        var delta4 = try t.reshape(try t.astype(delta_flat, .float32), &.{ b, s, hc, h });

        const x4 = try t.reshape(try t.astype(x, .float32), &.{ b, s, hc, h });
        if (m.delta_rms_match) {
            delta4 = try rmsMatchPerStreamF32(&t, delta4, x4);
        }
        const out4 = try t.add(try t.mul(m.one_plus_dk, x4), try t.mul(m.gamma_eff, delta4));
        return g.keep(try t.astype(try t.reshape(out4, &.{ b, s, hc_h }), dt));
    }
};

// ── LoopedQwen4Moe Base (drives `run_mod.Model` + `run_mod.tableForward`) ──

const ActiveCallMeta = struct {
    host_tokens: []const u32 = &.{},
    slot_ids: []const u32 = &.{},
    mode: abi.Mode = .decode,
};

const LoopedQwen4Moe = struct {
    pub const batches_decode = true;

    pub const Weights = struct {
        embed: TableEmbed.Weights,
        ple_layer: ?*ple.PleLayer = null,
        prelude: []const MoeLayer,
        core_pass0: []const MoeLayer,
        core_extra: []const []const MoeLayer,
        coda: []const MoeLayer,
        workspace_entry: ?HCWorkspaceEntry = null,
        /// `mixers[p_idx][j]`: optional mixer before core layer `j` on extra pass `p_idx`.
        mixers: []const []const ?HCCrossPassMixer = &.{},
        final_hc: HcGate,
        head: Linear,
        hc_count: c_int = 4,
        hidden_size: c_int = 2048,
        mixer_layer_tap: bool = true,
        loop_cd_omega: f32 = 0.15,
        loop_cd_ref_pass: u32 = 1,
        loop_cd_rms_match: bool = true,
        loop_cd_per_stream: bool = true,
        auto_thai_omega: bool = true,
        dflash_tap_mode: u8 = 1,
        dynamic_t_mode: u8 = 0,
        dynamic_t_min_tokens: u32 = 64,
        dynamic_lora_mode: u8 = 0,
        first_extra_attn_slot: ?u32 = null,
        num_phys_layers: u32 = 40,
        slot_runtimes: *std.AutoHashMapUnmanaged(u32, SlotRuntime),
        lora_router: *LoraRouter,
        active: *ActiveCallMeta,
    };

    fn applyLoopCd(
        g: *Graph,
        final: Array,
        ref_arr: Array,
        omegas: []const f32,
        rms_match: bool,
        per_stream: bool,
        b: c_int,
        s: c_int,
        hc: c_int,
        h: c_int,
    ) !Array {
        var any_nonzero = false;
        for (omegas) |om| {
            if (om != 0.0) {
                any_nonzero = true;
                break;
            }
        }
        if (!any_nonzero) return final;

        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(final);
        const mf = try t.astype(final, .float32);
        const rf = try t.astype(ref_arr, .float32);
        const diff = try t.sub(mf, rf);
        const scaled_diff = if (omegas.len == 1)
            try t.mulScalar(diff, omegas[0])
        else blk: {
            const om_arr = try t.fromSlice(f32, omegas, &.{ b, 1, 1 });
            break :blk try t.mul(diff, om_arr);
        };
        var h_cd = try t.add(mf, scaled_diff);
        if (rms_match) {
            if (per_stream) {
                const h4 = try t.reshape(h_cd, &.{ b, s, hc, h });
                const m4 = try t.reshape(mf, &.{ b, s, hc, h });
                const matched4 = try rmsMatchPerStreamF32(&t, h4, m4);
                h_cd = try t.reshape(matched4, &.{ b, s, hc * h });
            } else {
                const eps = try t.scalar(1e-6, .float32);
                const s_rms = try t.sqrt(try t.add(try t.mean(try t.mul(h_cd, h_cd), -1, true), eps));
                const r_rms = try t.sqrt(try t.add(try t.mean(try t.mul(mf, mf), -1, true), eps));
                h_cd = try t.mul(h_cd, try t.div(r_rms, s_rms));
            }
        }
        return g.keep(try t.astype(h_cd, dt));
    }

    fn wantsCapture(run: *const Run, target_id: u32) bool {
        for (run.capture_layers) |id| {
            if (id == target_id) return true;
        }
        return false;
    }

    fn isPreTapMode(mode: u8) bool {
        return mode >= 5 and mode <= 8;
    }

    fn contractTap(
        g: *Graph,
        w: *const Weights,
        h4_flat: Array,
        next_attn_hc: ?*const HcGate,
        mode: u8,
        b: c_int,
        s: c_int,
        eps: f32,
    ) !Array {
        var sub = g.scope();
        defer sub.deinit();
        const hc = w.hc_count;
        const H = w.hidden_size;
        const out = switch (mode) {
            0, 7 => (try w.final_hc.read(&sub, h4_flat, b, s, hc, H, eps)).mixed,
            1 => blk: {
                const gate = next_attn_hc orelse &w.final_hc;
                break :blk (try gate.read(&sub, h4_flat, b, s, hc, H, eps)).mixed;
            },
            2, 6 => try sub.mean(try sub.reshape(h4_flat, &.{ b, s, hc, H }), 2, false),
            3, 8 => try sub.sum(try sub.reshape(h4_flat, &.{ b, s, hc, H }), 2, false),
            4 => try sub.sliceAxis(h4_flat, 2, 0, H),
            9 => try sub.mean(try sub.rmsNorm(try sub.reshape(h4_flat, &.{ b, s, hc, H }), Array{}, eps), 2, false),
            else => (try w.final_hc.read(&sub, h4_flat, b, s, hc, H, eps)).mixed,
        };
        return g.keep(out);
    }

    fn captureContracted(
        g: *Graph,
        run: *const Run,
        w: *const Weights,
        capture_id: u32,
        h4_flat: Array,
        next_attn_hc: ?*const HcGate,
        b: c_int,
        s: c_int,
        eps: f32,
    ) !void {
        if (!wantsCapture(run, capture_id)) return;
        const tap = try contractTap(g, w, h4_flat, next_attn_hc, w.dflash_tap_mode, b, s, eps);
        defer g.drop(tap);
        try run.capture(g, capture_id, tap);
    }

    fn runLayer(
        L: *const MoeLayer,
        w: *const Weights,
        slot: u32,
        phys_layer: u32,
        can_capture_phys: bool,
        defer_post_capture: bool,
        capture_prev_from_attn_in: bool,
        next_attn_hc: ?*const HcGate,
        total_slots: usize,
        c: *Ctx,
        g: *Graph,
        run: *const Run,
        ids: Array,
        h: *Array,
        b: c_int,
        s: c_int,
        slot_states: []?*SlotRuntime,
    ) !void {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = slot;

        var cur = h.*;
        if (L.has_ple) {
            if (w.ple_layer) |pl| {
                cur = try pl.forwardAdd(&lg, cur, ids, w.active.host_tokens, w.active.slot_ids, c.positions, b, s);
            }
        }

        const attn_in = try L.attn_hc.read(&lg, cur, b, s, w.hc_count, w.hidden_size, c.shared.eps);

        // Zero-compute DFlash2 mode 1 (`post_next_attn_hc`): reuse this layer's `attn_in.mixed`
        // directly as the contracted tap for `phys_layer - 1` (bit-identical, zero extra matmuls!).
        if (capture_prev_from_attn_in and phys_layer > 0 and run.capture_layers.len > 0 and w.dflash_tap_mode == 1 and wantsCapture(run, phys_layer - 1)) {
            try run.capture(g, phys_layer - 1, attn_in.mixed);
        }

        // Pre-layer DFlash2 capture (modes 5..8)
        if (can_capture_phys and run.capture_layers.len > 0 and isPreTapMode(w.dflash_tap_mode) and wantsCapture(run, phys_layer)) {
            if (w.dflash_tap_mode == 5) {
                try run.capture(g, phys_layer, attn_in.mixed);
            } else {
                try captureContracted(g, run, w, phys_layer, cur, null, b, s, c.shared.eps);
            }
        }

        const attn_out = try Mixer.forward(&L.mixer, c, attn_in.mixed, slot_states);
        const mid_h = try HcGate.write(&lg, cur, attn_out, attn_in.inj, b, s, w.hc_count, w.hidden_size);

        const mlp_in = try L.mlp_hc.read(&lg, mid_h, b, s, w.hc_count, w.hidden_size, c.shared.eps);
        const mlp_out = try moe.mlp(&L.mlp, &lg, mlp_in.mixed);
        var end_h = try HcGate.write(&lg, mid_h, mlp_out, mlp_in.inj, b, s, w.hc_count, w.hidden_size);
        if (L.steering.active()) {
            end_h = try L.steering.apply(&lg, end_h, b, s, w.hc_count, w.hidden_size);
        }

        c.g = g;
        const old_h = h.*;
        h.* = try g.keep(end_h);
        g.drop(old_h);

        // Post-layer DFlash2 capture (modes 0..4, 9) on physical layer ID (final pass)
        if (can_capture_phys and !defer_post_capture and run.capture_layers.len > 0 and !isPreTapMode(w.dflash_tap_mode)) {
            try captureContracted(g, run, w, phys_layer, h.*, next_attn_hc, b, s, c.shared.eps);
        }
        // Fallback for synthetic tests asking for expanded slot IDs >= num_phys_layers
        if (slot >= w.num_phys_layers and run.capture_layers.len > 0) {
            try captureContracted(g, run, w, slot, h.*, next_attn_hc, b, s, c.shared.eps);
        }
        try run.cadence(slot, total_slots, h.*);
    }

    pub fn forward(w: *const Weights, shared: *const Shared, g: *Graph, ids: Array, run: Run) !run_mod.Out {
        var c = run.ctx(g, shared);
        var memo: Memo = .{ .g = g };
        c.memo = &memo;

        const is_batched = run.mode == .batched_rows;
        const b: c_int = if (is_batched) run.slots else 1;
        const bu: usize = @intCast(b);
        const s: c_int = run.rows;
        const su: usize = @intCast(s);
        if (bu > MAX_LANES) return error.TooManySlots;

        // Prepare per-slot runtime entries (Thai detector + Dynamic T1<->T2 router + QSA indexer caches)
        var slot_states: [MAX_LANES]?*SlotRuntime = @splat(null);
        var slot_omegas: [MAX_LANES]f32 = @splat(w.loop_cd_omega);
        const want_dyn_t = (w.dynamic_t_mode != 0 and w.core_extra.len > 0);
        const want_dyn_lora = (w.dynamic_lora_mode != 0);
        var need_tok_scan = false;
        for (0..bu) |bi| {
            const pos: u32 = if (bi < run.positions.len) run.positions[bi] else 0;
            const is_prefill_like = (pos == 0 or w.active.mode == .prefill or (run.capture_layers.len > 0 and su > 8));
            if ((w.auto_thai_omega or want_dyn_t or want_dyn_lora) and is_prefill_like) {
                need_tok_scan = true;
                break;
            }
        }
        var extracted_toks: []u32 = &.{};
        defer if (extracted_toks.len > 0) gpa.free(extracted_toks);
        if (need_tok_scan and w.active.host_tokens.len != bu * su and bu * su > 0) {
            extracted_toks = try gpa.alloc(u32, bu * su);
            try ple.PleLayer.extractTokensHost(w.active.host_tokens, ids, bu * su, extracted_toks);
        }
        const scan_toks: []const u32 = if (w.active.host_tokens.len == bu * su) w.active.host_tokens else extracted_toks;

        var any_use_extra = false;
        var any_trunk_lora = false;
        var any_code_lora = false;
        var any_lm_head_lora = false;
        for (0..bu) |bi| {
            const sid: u32 = if (bi < w.active.slot_ids.len) w.active.slot_ids[bi] else @intCast(bi);
            const pos: u32 = if (bi < run.positions.len) run.positions[bi] else 0;
            const is_prefill_like = (pos == 0 or w.active.mode == .prefill or (run.capture_layers.len > 0 and su > 8));
            const entry = try w.slot_runtimes.getOrPut(gpa, sid);
            if (!entry.found_existing) entry.value_ptr.* = .{};
            const rt = entry.value_ptr;
            if (pos == 0) {
                rt.resetQsa();
                rt.is_thai = false;
                rt.is_direct = false;
                rt.saw_hard_cue = false;
                rt.use_extra_passes = true;
                rt.use_trunk_lora = !want_dyn_lora;
                rt.use_code_lora = false;
                rt.use_lm_head_lora = true;
                rt.t_decided = false;
            }
            const lane_toks: []const u32 = if (scan_toks.len == bu * su) scan_toks[bi * su ..][0..su] else &.{};
            if ((w.auto_thai_omega or want_dyn_t or want_dyn_lora) and is_prefill_like and lane_toks.len > 0 and hasThaiTokens(lane_toks)) {
                rt.is_thai = true;
            }
            const total_prompt_len: u32 = pos + @as(u32, @intCast(su));
            const is_tail = (is_prefill_like and lane_toks.len > 0 and hasPromptTailThinkTag(lane_toks));
            if ((want_dyn_t or want_dyn_lora) and is_prefill_like and lane_toks.len > 0) {
                if (hasHardCueTokens(lane_toks)) rt.saw_hard_cue = true;
                if (is_tail) rt.is_direct = hasClosedThinkTail(lane_toks);
            }
            if (want_dyn_t and is_prefill_like and lane_toks.len > 0) {
                // Do not downgrade tiny prefix-header chunks (e.g. 4-token `<|im_start|>user\n` cached across all requests).
                if (is_tail or total_prompt_len > 16) {
                    var want_extra = decideUseExtraPasses(w.dynamic_t_mode, w.dynamic_t_min_tokens, lane_toks, total_prompt_len);
                    if (!want_extra and rt.saw_hard_cue and !hasClosedThinkTail(lane_toks) and (w.dynamic_t_mode == 1 or w.dynamic_t_mode == 3)) {
                        want_extra = true;
                    }
                    // Hot-prefix-cache safety: if resuming at pos > 0 from a T=1 cached prefix whose extra-pass KV slot is empty, stay on T=1!
                    if (want_extra and pos > 0) {
                        if (run.cache_ops) |co| if (w.first_extra_attn_slot) |eslot| if (bi < run.caches.len) {
                            if (co.len(run.caches[bi], eslot) < pos) want_extra = false;
                        };
                    }
                    if (!rt.t_decided or is_tail) {
                        rt.use_extra_passes = want_extra;
                        rt.t_decided = is_tail;
                    }
                } else {
                    // Shared chat header chunk: stay on T=T_max so extra-pass prefix cache stays valid!
                    rt.use_extra_passes = true;
                }
            }
            if (!want_dyn_t) rt.use_extra_passes = (w.core_extra.len > 0);
            if (want_dyn_lora and is_prefill_like and lane_toks.len > 0) {
                if (is_tail or total_prompt_len > 16) {
                    const has_code = w.lora_router.has_code_bank;
                    switch (w.dynamic_lora_mode) {
                        1 => {
                            // Smart auto: trunk LoRA ON for T>=2 thinking, OFF (+ fused QKV/GDN-in!) for T=1 direct; optional code bank on non-Thai code.
                            if (has_code and !rt.is_thai and (rt.saw_hard_cue or rt.is_direct)) {
                                rt.use_trunk_lora = false;
                                rt.use_code_lora = true;
                            } else {
                                rt.use_trunk_lora = rt.use_extra_passes and !rt.is_direct;
                                rt.use_code_lora = false;
                            }
                            rt.use_lm_head_lora = true;
                        },
                        2 => {
                            // Thai-routed trunk: trunk LoRA ON only for Thai prompts; non-Thai/code runs pure fused base (+ optional code bank); lm_head always ON.
                            rt.use_trunk_lora = rt.is_thai;
                            rt.use_code_lora = (!rt.is_thai) and has_code;
                            rt.use_lm_head_lora = true;
                        },
                        3 => {
                            // Thai-only full: both trunk and lm_head ON only for Thai prompts.
                            rt.use_trunk_lora = rt.is_thai;
                            rt.use_code_lora = (!rt.is_thai) and has_code;
                            rt.use_lm_head_lora = rt.is_thai;
                        },
                        else => {
                            rt.use_trunk_lora = true;
                            rt.use_code_lora = false;
                            rt.use_lm_head_lora = true;
                        },
                    }
                } else {
                    // Shared chat header chunk: keep neutral base weights.
                    rt.use_trunk_lora = false;
                    rt.use_code_lora = false;
                    rt.use_lm_head_lora = true;
                }
            }
            if (is_tail and (want_dyn_t or want_dyn_lora)) {
                kit.log.info("[looped_qwen4_moe] dynamic_t slot={d} pos={d} len={d} thai={} cue={} -> T={d} lora(trunk={},code={},lm={})\n", .{
                    sid,
                    pos,
                    total_prompt_len,
                    rt.is_thai,
                    rt.saw_hard_cue,
                    if (rt.use_extra_passes and w.core_extra.len > 0) (1 + w.core_extra.len) else 1,
                    rt.use_trunk_lora,
                    rt.use_code_lora,
                    rt.use_lm_head_lora,
                });
            }
            if (rt.use_extra_passes and w.core_extra.len > 0) any_use_extra = true;
            if (rt.use_trunk_lora) any_trunk_lora = true;
            if (rt.use_code_lora) any_code_lora = true;
            if (rt.use_lm_head_lora) any_lm_head_lora = true;
            slot_states[bi] = rt;
            slot_omegas[bi] = if (w.auto_thai_omega and rt.is_thai) 0.0 else w.loop_cd_omega;
        }
        if (want_dyn_lora) {
            w.lora_router.apply(any_trunk_lora, any_code_lora, any_lm_head_lora);
        }
        const run_extra = (w.core_extra.len > 0) and any_use_extra;

        // Embed tokens [B, S, H] and tile to 4-stream HC [B, S, hc * H]
        const emb = try run.input(g, try TableEmbed.forward(&w.embed, &c, ids), ids);
        var tile_parts: [8]Array = undefined;
        const hcu: usize = @intCast(w.hc_count);
        for (0..hcu) |k| tile_parts[k] = emb;
        var h = try g.concat(tile_parts[0..hcu], -1);

        const n_pre = w.prelude.len;
        const n_core = w.core_pass0.len;
        const n_extra = w.core_extra.len;
        const n_coda = w.coda.len;
        const total_slots = n_pre + (1 + n_extra) * n_core + n_coda;
        var slot: u32 = 0;

        // 1. Prelude (layers 0 .. core_start - 1)
        for (w.prelude, 0..) |*L, i| {
            const next_hc: ?*const HcGate = if (i + 1 < n_pre) &w.prelude[i + 1].attn_hc else if (n_core > 0) &w.core_pass0[0].attn_hc else if (n_coda > 0) &w.coda[0].attn_hc else null;
            const next_has_ple = (i + 1 < n_pre) and w.prelude[i + 1].has_ple;
            const defer_mode1 = (w.dflash_tap_mode == 1) and !next_has_ple and ((i + 1 < n_pre) or (!run_extra and n_core > 0));
            const cap_prev = (i > 0) and !L.has_ple;
            try runLayer(L, w, slot, @intCast(i), true, defer_mode1, cap_prev, next_hc, total_slots, &c, g, &run, ids, &h, b, s, slot_states[0..bu]);
            slot += 1;
        }
        const anchor = try g.keep(h);
        defer g.drop(anchor);

        // Allocate layer_tap buffers if needed (only keep tensors for core layers that actually have a mixer!)
        const need_taps = run_extra and w.mixer_layer_tap;
        var prev_taps: []?Array = if (need_taps) try gpa.alloc(?Array, n_core) else &.{};
        defer {
            for (prev_taps) |mt| if (mt) |t_arr| g.drop(t_arr);
            if (need_taps) gpa.free(prev_taps);
        }
        if (need_taps) @memset(prev_taps, null);

        // 2. Core pass 0 (frozen base weights)
        const core0_is_final = !run_extra;
        for (w.core_pass0, 0..) |*L, j| {
            if (need_taps and w.mixers.len > 0 and w.mixers[0][j] != null) {
                prev_taps[j] = try g.keep(h);
            }
            const phys: u32 = @intCast(n_pre + j);
            const next_hc: ?*const HcGate = if (j + 1 < n_core) &w.core_pass0[j + 1].attn_hc else if (n_coda > 0) &w.coda[0].attn_hc else null;
            const defer_mode1 = core0_is_final and (w.dflash_tap_mode == 1) and ((j + 1 < n_core) or (n_coda > 0));
            const cap_prev = core0_is_final and (j > 0 or n_pre > 0);
            try runLayer(L, w, slot, phys, core0_is_final, defer_mode1, cap_prev, next_hc, total_slots, &c, g, &run, ids, &h, b, s, slot_states[0..bu]);
            slot += 1;
        }

        // Mixed-batch safety: if a batched decode combines T=1 and T=2 slots, keep pass-0 h for T=1 lanes!
        var all_use_extra = true;
        for (0..bu) |bi| {
            if (slot_states[bi]) |rt| {
                if (!rt.use_extra_passes) {
                    all_use_extra = false;
                    break;
                }
            }
        }
        const need_pass0_blend = run_extra and !all_use_extra and bu > 1;
        const h_pass0_saved: ?Array = if (need_pass0_blend) try g.keep(h) else null;
        defer if (h_pass0_saved) |hs| g.drop(hs);

        // 3. Extra recurrent core passes p = 1 .. T - 1 (skipped on dynamic T=1 slots!)
        if (run_extra) {
            const ws = &(w.workspace_entry orelse return error.MissingWeight);
            var m_prev = try g.keep(h);
            defer g.drop(m_prev);
            var m_ref: ?Array = if (w.loop_cd_omega != 0.0 and w.loop_cd_ref_pass == 1) try g.keep(h) else null;
            defer if (m_ref) |mr| g.drop(mr);

            for (0..n_extra) |p_idx| {
                const h_in = try ws.forward(p_idx, g, anchor, m_prev, b, s, w.hc_count, w.hidden_size);
                g.drop(h);
                h = h_in;

                const is_final_pass = (p_idx + 1 == n_extra);
                const want_next_taps = need_taps and !is_final_pass;
                var cur_taps: []?Array = if (want_next_taps) try gpa.alloc(?Array, n_core) else &.{};
                defer {
                    for (cur_taps) |mt| if (mt) |t_arr| g.drop(t_arr);
                    if (want_next_taps) gpa.free(cur_taps);
                }
                if (want_next_taps) @memset(cur_taps, null);

                const pass_layers = w.core_extra[p_idx];
                const pass_mixers = w.mixers[p_idx];
                for (pass_layers, 0..) |*L, j| {
                    // Save pre-mixer input for next pass's layer_tap (matches FlashCoreStep exactly!)
                    if (want_next_taps and w.mixers[p_idx + 1][j] != null) {
                        cur_taps[j] = try g.keep(h);
                    }
                    if (pass_mixers[j]) |*mx| {
                        const m_src = if (need_taps) (prev_taps[j] orelse m_prev) else m_prev;
                        const h_mix = try mx.forward(g, h, m_src, b, s, w.hc_count, w.hidden_size);
                        g.drop(h);
                        h = h_mix;
                    }
                    const phys: u32 = @intCast(n_pre + j);
                    const is_last_core_final = is_final_pass and (j + 1 == n_core);
                    const next_has_mixer = (j + 1 < n_core) and (pass_mixers[j + 1] != null);
                    const defer_post = is_last_core_final or (is_final_pass and w.dflash_tap_mode == 1 and (j + 1 < n_core) and !next_has_mixer);
                    const cap_prev = is_final_pass and (j > 0) and (pass_mixers[j] == null);
                    const next_hc: ?*const HcGate = if (j + 1 < n_core) &pass_layers[j + 1].attn_hc else if (n_coda > 0) &w.coda[0].attn_hc else null;
                    try runLayer(L, w, slot, phys, is_final_pass, defer_post, cap_prev, next_hc, total_slots, &c, g, &run, ids, &h, b, s, slot_states[0..bu]);
                    slot += 1;
                }

                if (want_next_taps) {
                    for (prev_taps, cur_taps) |*pt, *ct| {
                        if (pt.*) |old| g.drop(old);
                        pt.* = ct.*;
                        ct.* = null;
                    }
                }
                if (w.loop_cd_omega != 0.0 and !is_final_pass and p_idx + 2 == w.loop_cd_ref_pass) {
                    if (m_ref) |old| g.drop(old);
                    m_ref = try g.keep(h);
                }
                const old_mp = m_prev;
                m_prev = try g.keep(h);
                g.drop(old_mp);
            }

            if (w.loop_cd_omega != 0.0) {
                if (m_ref) |ref_arr| {
                    const h_cd = try applyLoopCd(
                        g,
                        h,
                        ref_arr,
                        slot_omegas[0..bu],
                        w.loop_cd_rms_match,
                        w.loop_cd_per_stream,
                        b,
                        s,
                        w.hc_count,
                        w.hidden_size,
                    );
                    if (h_cd.ctx != h.ctx) {
                        g.drop(h);
                        h = h_cd;
                    }
                }
            }
            // Capture final core layer (e.g., layer 27) AFTER LoopCD so DFlash sees exact Coda input
            // (For mode 1 with coda present, coda[0].attn_in.mixed publishes it with zero extra compute.)
            if (h_pass0_saved) |h0| {
                var mask_vals: [MAX_LANES]bool = undefined;
                for (0..bu) |bi| mask_vals[bi] = if (slot_states[bi]) |rt| rt.use_extra_passes else true;
                const mask_arr = try g.fromSlice(bool, mask_vals[0..bu], &.{ b, 1, 1 });
                const h_blended = try g.where(mask_arr, h, h0);
                g.drop(h);
                h = h_blended;
            }
            if (n_core > 0 and run.capture_layers.len > 0 and !isPreTapMode(w.dflash_tap_mode) and !(w.dflash_tap_mode == 1 and n_coda > 0)) {
                const last_core_phys: u32 = @intCast(n_pre + n_core - 1);
                const next_hc: ?*const HcGate = if (n_coda > 0) &w.coda[0].attn_hc else null;
                try captureContracted(g, &run, w, last_core_phys, h, next_hc, b, s, shared.eps);
            }
        } else if (n_extra > 0) {
            slot += @intCast(n_extra * n_core);
        }

        // 4. Coda (layers core_end .. N - 1)
        for (w.coda, 0..) |*L, k| {
            const phys: u32 = @intCast(n_pre + n_core + k);
            const next_hc: ?*const HcGate = if (k + 1 < n_coda) &w.coda[k + 1].attn_hc else null;
            const defer_mode1 = (w.dflash_tap_mode == 1) and (k + 1 < n_coda);
            const cap_prev = (k > 0) or (n_core > 0);
            try runLayer(L, w, slot, phys, true, defer_mode1, cap_prev, next_hc, total_slots, &c, g, &run, ids, &h, b, s, slot_states[0..bu]);
            slot += 1;
        }

        // 5. Final 4-stream HC contraction (`hyper_connection_mixer`) -> `lm_head`
        c.g = g;
        const contracted = try w.final_hc.read(g, h, b, s, w.hc_count, w.hidden_size, shared.eps);
        return run.finish(g, &c, contracted.mixed, LmHead, &w.head);
    }
};

// ── Owned weights & Reader ──

const Owned = struct {
    arrs: std.ArrayList(Array) = .empty,

    fn own(o: *Owned, a: Array) !void {
        if (a.ctx != null) try o.arrs.append(gpa, a);
    }

    fn linear(o: *Owned, l: Linear) !void {
        try o.own(l.w);
        try o.own(l.s);
        try o.own(l.b);
        try o.own(l.bias);
    }

    fn bank(o: *Owned, bk: moe.Bank) !void {
        try o.own(bk.w);
        try o.own(bk.s);
        try o.own(bk.b);
    }

    fn hc(o: *Owned, g: HcGate) !void {
        try o.linear(g.down);
        try o.linear(g.up);
        try o.linear(g.inject);
    }

    fn deinit(o: *Owned) void {
        for (o.arrs.items) |a| _ = mlx.mlx_array_free(a);
        o.arrs.deinit(gpa);
    }
};

const SidecarMeta = struct {
    delta_rms_match: bool = true,
    gates_prefolded_tanh: bool = false,
    sushi_compat: bool = false,
    s_hat_rms_match: bool = true,
    mixer_layer_tap: bool = true,
    loaded: bool = false,
};

const Reader = struct {
    src: *const quant_abi.Source,
    prefix: []const u8,
    c: *const config.Config,
    s: ops.Stream,
    trunk_zero_centered: bool = false,
    extra_map: mlx.mlx_map_string_to_array = .{ .ctx = null },
    extra_meta: mlx.mlx_map_string_to_string = .{ .ctx = null },
    svd_map: mlx.mlx_map_string_to_array = .{ .ctx = null },
    svd_meta: mlx.mlx_map_string_to_string = .{ .ctx = null },
    code_svd_map: mlx.mlx_map_string_to_array = .{ .ctx = null },
    code_svd_meta: mlx.mlx_map_string_to_string = .{ .ctx = null },
    steer_map: mlx.mlx_map_string_to_array = .{ .ctx = null },
    steer_meta: mlx.mlx_map_string_to_string = .{ .ctx = null },
    sidecar_meta: SidecarMeta = .{},

    fn openSidecar(r: *Reader, model_dir: []const u8) void {
        var pb: [std.fs.max_path_bytes]u8 = undefined;
        const io = std.Io.Threaded.global_single_threaded.io();
        if (std.fmt.bufPrint(&pb, "{s}/loop_adapter_mlx.json", .{model_dir})) |jp| {
            if (std.Io.Dir.cwd().readFileAlloc(io, jp, gpa, .limited(2 << 20))) |jbytes| {
                defer gpa.free(jbytes);
                if (std.json.parseFromSlice(std.json.Value, gpa, jbytes, .{})) |parsed| {
                    defer parsed.deinit();
                    if (parsed.value == .object) {
                        const obj = parsed.value.object;
                        r.sidecar_meta.loaded = true;
                        if (obj.get("delta_rms_match")) |v| if (v == .bool) {
                            r.sidecar_meta.delta_rms_match = v.bool;
                        };
                        if (obj.get("gates_prefolded_tanh")) |v| if (v == .bool) {
                            r.sidecar_meta.gates_prefolded_tanh = v.bool;
                        };
                        if (obj.get("sushi_compat")) |v| if (v == .bool) {
                            r.sidecar_meta.sushi_compat = v.bool;
                        };
                        if (obj.get("s_hat_mode")) |v| if (v == .string) {
                            r.sidecar_meta.s_hat_rms_match = !std.mem.eql(u8, v.string, "mul_ref_rms");
                        };
                        if (obj.get("mixer_source")) |v| if (v == .string) {
                            r.sidecar_meta.mixer_layer_tap = !std.mem.eql(u8, v.string, "core_exit");
                        };
                    }
                } else |_| {}
            } else |_| {}
        } else |_| {}

        const fileExists = struct {
            fn call(io_ctx: std.Io, path_s: []const u8) bool {
                _ = std.Io.Dir.cwd().statFile(io_ctx, path_s, .{}) catch return false;
                return true;
            }
        }.call;

        for ([_][]const u8{ "loop_adapter_mlx.safetensors", "loop_adapter.safetensors" }) |fname| {
            const path = bufPrintZ(&pb, "{s}/{s}", .{ model_dir, fname }) catch continue;
            if (!fileExists(io, path)) continue;
            var m = mlx.mlx_map_string_to_array_new();
            var meta = mlx.mlx_map_string_to_string_new();
            const cpu = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cpu);
            if (mlx.mlx_load_safetensors(&m, &meta, path.ptr, cpu) == 0) {
                r.extra_map = m;
                r.extra_meta = meta;
                break;
            }
            _ = mlx.mlx_map_string_to_array_free(m);
            _ = mlx.mlx_map_string_to_string_free(meta);
        }
        // Optional SVD-merged HF LoRA sidecar (`extra_svd_lora.safetensors`)
        if (bufPrintZ(&pb, "{s}/extra_svd_lora.safetensors", .{model_dir})) |path| {
            if (fileExists(io, path)) {
                var m = mlx.mlx_map_string_to_array_new();
                var meta = mlx.mlx_map_string_to_string_new();
                const cpu = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(cpu);
                if (mlx.mlx_load_safetensors(&m, &meta, path.ptr, cpu) == 0) {
                    r.svd_map = m;
                    r.svd_meta = meta;
                } else {
                    _ = mlx.mlx_map_string_to_array_free(m);
                    _ = mlx.mlx_map_string_to_string_free(meta);
                }
            }
        } else |_| {}
        // Optional code-specialist SVD trunk LoRA sidecar (`extra_svd_lora_code.safetensors`)
        if (bufPrintZ(&pb, "{s}/extra_svd_lora_code.safetensors", .{model_dir})) |path| {
            if (fileExists(io, path)) {
                var m = mlx.mlx_map_string_to_array_new();
                var meta = mlx.mlx_map_string_to_string_new();
                const cpu = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(cpu);
                if (mlx.mlx_load_safetensors(&m, &meta, path.ptr, cpu) == 0) {
                    r.code_svd_map = m;
                    r.code_svd_meta = meta;
                } else {
                    _ = mlx.mlx_map_string_to_array_free(m);
                    _ = mlx.mlx_map_string_to_string_free(meta);
                }
            }
        } else |_| {}
        // Optional per-layer residual steering / ablation sidecar (`steering_vectors.safetensors`)
        if (bufPrintZ(&pb, "{s}/steering_vectors.safetensors", .{model_dir})) |path| {
            if (fileExists(io, path)) {
                var m = mlx.mlx_map_string_to_array_new();
                var meta = mlx.mlx_map_string_to_string_new();
                const cpu = mlx.mlx_default_cpu_stream_new();
                defer _ = mlx.mlx_stream_free(cpu);
                if (mlx.mlx_load_safetensors(&m, &meta, path.ptr, cpu) == 0) {
                    r.steer_map = m;
                    r.steer_meta = meta;
                } else {
                    _ = mlx.mlx_map_string_to_array_free(m);
                    _ = mlx.mlx_map_string_to_string_free(meta);
                }
            }
        } else |_| {}
    }

    fn close(r: *Reader) void {
        if (r.extra_map.ctx != null) _ = mlx.mlx_map_string_to_array_free(r.extra_map);
        if (r.extra_meta.ctx != null) _ = mlx.mlx_map_string_to_string_free(r.extra_meta);
        if (r.svd_map.ctx != null) _ = mlx.mlx_map_string_to_array_free(r.svd_map);
        if (r.svd_meta.ctx != null) _ = mlx.mlx_map_string_to_string_free(r.svd_meta);
        if (r.code_svd_map.ctx != null) _ = mlx.mlx_map_string_to_array_free(r.code_svd_map);
        if (r.code_svd_meta.ctx != null) _ = mlx.mlx_map_string_to_string_free(r.code_svd_meta);
        if (r.steer_map.ctx != null) _ = mlx.mlx_map_string_to_array_free(r.steer_map);
        if (r.steer_meta.ctx != null) _ = mlx.mlx_map_string_to_string_free(r.steer_meta);
    }

    fn shareFromMap(map: mlx.mlx_map_string_to_array, full: []const u8) Array {
        if (map.ctx == null) return .{};
        var kb: [320]u8 = undefined;
        const kz = bufPrintZ(&kb, "{s}", .{full}) catch return .{};
        var v = mlx.mlx_array_new();
        if (mlx.mlx_map_string_to_array_get(&v, map, kz.ptr) == 0 and v.ctx != null) return v;
        _ = mlx.mlx_array_free(v);
        return .{};
    }

    fn name(r: *const Reader, buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}." ++ fmt, .{r.prefix} ++ args);
    }

    fn has(r: *const Reader, full: []const u8) bool {
        if (r.src.tensor(full).ctx != null) return true;
        if (r.extra_map.ctx != null) {
            var kb: [320]u8 = undefined;
            const kz = bufPrintZ(&kb, "{s}", .{full}) catch return false;
            var v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v);
            return mlx.mlx_map_string_to_array_get(&v, r.extra_map, kz.ptr) == 0 and v.ctx != null;
        }
        return false;
    }

    fn share(r: *const Reader, full: []const u8) !Array {
        const a = r.src.tensor(full);
        if (a.ctx != null) {
            var h = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_array_set(&h, .{ .ctx = a.ctx }));
            return h;
        }
        if (r.extra_map.ctx != null) {
            var kb: [320]u8 = undefined;
            const kz = bufPrintZ(&kb, "{s}", .{full}) catch return .{};
            var v = mlx.mlx_array_new();
            if (mlx.mlx_map_string_to_array_get(&v, r.extra_map, kz.ptr) == 0 and v.ctx != null) return v;
            _ = mlx.mlx_array_free(v);
        }
        return .{};
    }

    fn need(r: *const Reader, full: []const u8) !Array {
        const a = try r.share(full);
        if (a.ctx == null) return error.MissingWeight;
        return a;
    }

    /// Computes median of a 1D/ND tensor in F32 on host to classify 0-centered (`< 0.5`) vs 1-centered (`>= 0.5`).
    fn arrayMedianF32(a: Array, s: ops.Stream) !f32 {
        var f32_a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f32_a);
        try mlx.check(mlx.mlx_astype(&f32_a, a, .float32, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const n_elem = mlx.mlx_array_size(f32_a);
        if (n_elem == 0) return 1.0;
        const sh = [_]c_int{@intCast(n_elem)};
        try mlx.check(mlx.mlx_reshape(&flat, f32_a, &sh, 1, s));
        try mlx.check(mlx.mlx_array_eval(flat));
        const ptr = mlx.mlx_array_data_float32(flat) orelse return 1.0;
        const copy = try gpa.alloc(f32, n_elem);
        defer gpa.free(copy);
        @memcpy(copy, ptr[0..n_elem]);
        std.mem.sort(f32, copy, {}, std.sort.asc(f32));
        return copy[n_elem / 2];
    }

    /// Infer checkpoint-wide trunk zero-centered norm convention from early layers' `hc_norm.weight`.
    fn detectTrunkNormConvention(r: *Reader) !void {
        var nb: [256]u8 = undefined;
        var meds: [8]f32 = undefined;
        var n_med: usize = 0;
        const probe_n = @min(r.c.num_hidden_layers, 4);
        for (0..probe_n) |li| {
            const k = try r.name(&nb, "layers.{d}.attn_hyper_connection.hc_norm.weight", .{li});
            const a = try r.share(k);
            if (a.ctx != null) {
                defer _ = mlx.mlx_array_free(a);
                meds[n_med] = try arrayMedianF32(a, r.s);
                n_med += 1;
            }
        }
        if (n_med == 0) {
            r.trunk_zero_centered = false;
            return;
        }
        std.mem.sort(f32, meds[0..n_med], {}, std.sort.asc(f32));
        r.trunk_zero_centered = meds[n_med / 2] < 0.5;
    }

    /// Loads a norm weight, optionally adding +1.0 when `zero_centered` is true, and optionally reshaping to `[hc, H]`.
    fn loadNorm(r: *const Reader, owned: *Owned, full: []const u8, add_one: bool, keep_f32: bool, reshape_hc: bool) !Array {
        const raw = try r.need(full);
        defer _ = mlx.mlx_array_free(raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        var cur = try g.astype(raw, .float32);
        if (add_one) {
            cur = try g.addScalar(cur, 1.0);
        }
        if (reshape_hc) {
            cur = try g.reshape(cur, &.{ @intCast(r.c.hc_count), @intCast(r.c.hidden_size) });
        }
        if (!keep_f32) {
            cur = try g.astype(cur, .bfloat16);
        }
        const out = g.escape(cur);
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try owned.own(out);
        return out;
    }

    fn solveQuant(r: *const Reader, w: Array, sc: Array, in_dim: u32) struct { bits: u32, gs: u32, mode: QuantMode } {
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(sc);
        const w_cols: u32 = if (ws.len >= 2) @intCast(ws[ws.len - 1]) else 0;
        const s_cols: u32 = if (ss.len >= 2) @intCast(ss[ss.len - 1]) else 0;
        const mode: QuantMode = switch (r.c.quant.mode) {
            .nvfp4 => .nvfp4,
            .mxfp4 => .mxfp4,
            .mxfp8 => .mxfp8,
            else => .affine,
        };
        if (in_dim > 0 and w_cols > 0 and s_cols > 0) {
            return .{ .bits = (w_cols * 32) / in_dim, .gs = in_dim / s_cols, .mode = mode };
        }
        return .{
            .bits = if (r.c.quant.bits > 0) r.c.quant.bits else 5,
            .gs = if (r.c.quant.group_size > 0) r.c.quant.group_size else 64,
            .mode = mode,
        };
    }

    fn proj(r: *const Reader, base: []const u8, in_dim: u32) !Linear {
        var nb: [320]u8 = undefined;
        const w = try r.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        errdefer _ = mlx.mlx_array_free(w);
        const sc = try r.share(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}));
        errdefer if (sc.ctx != null) {
            _ = mlx.mlx_array_free(sc);
        };
        const bi = try r.share(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}));
        errdefer if (bi.ctx != null) {
            _ = mlx.mlx_array_free(bi);
        };
        if (sc.ctx != null) {
            const qp = r.solveQuant(w, sc, in_dim);
            return .{ .w = w, .s = sc, .b = bi, .bits = qp.bits, .group_size = qp.gs, .mode = qp.mode };
        }
        var src_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(src_w);
        if (mlx.mlx_array_dtype(w) != .bfloat16) {
            try mlx.check(mlx.mlx_astype(&src_w, w, .bfloat16, r.s));
        } else {
            try mlx.check(mlx.mlx_array_set(&src_w, w));
        }
        var tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr);
        try mlx.check(mlx.mlx_transpose(&tr, src_w, r.s));
        const copy = try arr_util.materializedOwnedCopy(r.s, tr);
        errdefer _ = mlx.mlx_array_free(copy);
        try mlx.check(mlx.mlx_array_eval(copy));
        _ = mlx.mlx_array_free(w);
        if (bi.ctx != null) _ = mlx.mlx_array_free(bi);
        return .{ .w = copy };
    }

    fn tableAt(r: *const Reader, base: []const u8, in_dim: u32) !Linear {
        var nb: [320]u8 = undefined;
        const w = try r.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        errdefer _ = mlx.mlx_array_free(w);
        const sc = try r.share(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}));
        errdefer if (sc.ctx != null) {
            _ = mlx.mlx_array_free(sc);
        };
        const bi = try r.share(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}));
        errdefer if (bi.ctx != null) {
            _ = mlx.mlx_array_free(bi);
        };
        if (sc.ctx == null) {
            if (bi.ctx != null) _ = mlx.mlx_array_free(bi);
            if (mlx.mlx_array_dtype(w) == .bfloat16) return .{ .w = w };
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, w, .bfloat16, r.s));
            try mlx.check(mlx.mlx_array_eval(bf));
            _ = mlx.mlx_array_free(w);
            return .{ .w = bf };
        }
        const qp = r.solveQuant(w, sc, in_dim);
        return .{ .w = w, .s = sc, .b = bi, .bits = qp.bits, .group_size = qp.gs, .mode = qp.mode };
    }

    fn moeBank(r: *const Reader, base: []const u8, in_dim: u32) !moe.Bank {
        var nb: [320]u8 = undefined;
        const w = try r.need(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}));
        errdefer _ = mlx.mlx_array_free(w);
        const sc = try r.share(try std.fmt.bufPrint(&nb, "{s}.scales", .{base}));
        errdefer if (sc.ctx != null) {
            _ = mlx.mlx_array_free(sc);
        };
        const bi = try r.share(try std.fmt.bufPrint(&nb, "{s}.biases", .{base}));
        errdefer if (bi.ctx != null) {
            _ = mlx.mlx_array_free(bi);
        };
        if (sc.ctx != null) {
            const qp = r.solveQuant(w, sc, in_dim);
            return .{
                .w = w,
                .s = sc,
                .b = bi,
                .qp = .{ .bits = qp.bits, .group_size = qp.gs, .mode = qp.mode },
            };
        }
        // Dense MoE bank: kit `gatherExpertMm` expects [E, in, out] BF16!
        var src_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(src_w);
        if (mlx.mlx_array_dtype(w) != .bfloat16) {
            try mlx.check(mlx.mlx_astype(&src_w, w, .bfloat16, r.s));
        } else {
            try mlx.check(mlx.mlx_array_set(&src_w, w));
        }
        var sw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sw);
        try mlx.check(mlx.mlx_swapaxes(&sw, src_w, 1, 2, r.s));
        const copy = try arr_util.materializedOwnedCopy(r.s, sw);
        errdefer _ = mlx.mlx_array_free(copy);
        try mlx.check(mlx.mlx_array_eval(copy));
        _ = mlx.mlx_array_free(w);
        if (bi.ctx != null) _ = mlx.mlx_array_free(bi);
        return .{
            .w = copy,
            .qp = .{ .bits = 16, .group_size = 64, .mode = .affine },
        };
    }
};

fn probePrefix(src: *const quant_abi.Source) ?[]const u8 {
    for ([_][]const u8{ "language_model.model", "model.language_model", "model" }) |p| {
        var nb: [96]u8 = undefined;
        const k = std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{p}) catch continue;
        if (src.tensor(k).ctx != null) return p;
    }
    return null;
}

fn joinRows(owned: *Owned, parts: []const *Linear, s: ops.Stream) !Joined {
    var triples: [4][3]*mlx.mlx_array = undefined;
    const bits = parts[0].bits;
    const gs = parts[0].group_size;
    const mode = parts[0].mode;
    for (parts, 0..) |l, i| {
        if (l.s.ctx == null or l.ext != null or l.lora_count > 0 or l.bits != bits or l.group_size != gs or l.mode != mode) return .{};
        triples[i] = .{ &l.w, &l.s, &l.b };
    }
    const fused = (fuseRowGroup(triples[0..parts.len], s) catch return .{}) orelse return .{};
    const lin: Linear = .{ .w = fused.w, .s = fused.s, .b = fused.b, .bits = bits, .group_size = gs, .mode = mode };
    try owned.linear(lin);
    return .{ .lin = lin, .widths = fused.widths };
}

fn loadHcGate(r: *const Reader, owned: *Owned, base: []const u8, has_inject: bool) !HcGate {
    var nb: [320]u8 = undefined;
    const hc_h = r.c.hcHidden();
    const hc_norm = try r.loadNorm(owned, try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}), r.trunk_zero_centered, false, true);
    const down = try r.proj(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}), hc_h);
    try owned.linear(down);
    const up = try r.proj(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}), r.c.hc_lowrank);
    try owned.linear(up);
    var inject: Linear = .{};
    if (has_inject) {
        inject = try r.proj(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base}), hc_h);
        try owned.linear(inject);
    }
    return .{ .hc_norm = hc_norm, .down = down, .up = up, .inject = inject };
}

// ── Loaded Model & Layer Construction ──

const Loaded = struct {
    base: run_mod.Model(LoopedQwen4Moe),
    caps: abi.Caps,
    owned: Owned = .{},
    geo: gdn.Geo,
    attn_geo: GatedAttention.Geo,
    angles: AngleCache = .{},
    ple_layer: ?ple.PleLayer = null,
    slot_runtimes: std.AutoHashMapUnmanaged(u32, SlotRuntime) = .empty,
    lora_router: LoraRouter = .{},
    active_meta: ActiveCallMeta = .{},
    prelude: []MoeLayer = &.{},
    core_pass0: []MoeLayer = &.{},
    core_extra: [][]MoeLayer = &.{},
    coda: []MoeLayer = &.{},
    ws_passes: []WorkspacePass = &.{},
    mixers: [][]?HCCrossPassMixer = &.{},

    fn release(m: *Loaded) void {
        var it = m.slot_runtimes.iterator();
        while (it.next()) |e| e.value_ptr.deinit();
        m.slot_runtimes.deinit(gpa);
        m.lora_router.deinit();
        if (m.ple_layer) |*pl| pl.deinit();
        m.angles.deinit();
        gdn.freeConsts(&m.geo);
        m.base.shared.deinit();
        m.owned.deinit();
        if (m.prelude.len > 0) gpa.free(m.prelude);
        if (m.core_pass0.len > 0) gpa.free(m.core_pass0);
        for (m.core_extra) |sl| if (sl.len > 0) gpa.free(sl);
        if (m.core_extra.len > 0) gpa.free(m.core_extra);
        if (m.coda.len > 0) gpa.free(m.coda);
        if (m.ws_passes.len > 0) gpa.free(m.ws_passes);
        for (m.mixers) |sl| if (sl.len > 0) gpa.free(sl);
        if (m.mixers.len > 0) gpa.free(m.mixers);
    }
};

fn loadPle(m: *Loaded, r: *const Reader, c: *const config.Config, model_dir: []const u8, ple_phys: u32, act: mlx.mlx_dtype) !ple.PleLayer {
    var pl: ple.PleLayer = .{
        .hash = ple.buildDefaultHash(c, 0),
        .hc_count = @intCast(c.hc_count),
        .hidden_size = @intCast(c.hidden_size),
        .conv_kernel_size = @intCast(c.ple_conv_kernel_size),
        .conv_dilation = @intCast(c.ngram_size),
        .conv_state_len = @intCast((c.ple_conv_kernel_size - 1) * c.ngram_size),
        .eps = c.rms_norm_eps,
        .act = act,
    };
    errdefer pl.deinit();

    var nb: [320]u8 = undefined;

    // Load exact hash vectors from checkpoint if present (overrides computed defaults bit-for-bit!)
    const readI64Vec = struct {
        fn call(rd: *const Reader, key: []const u8, dst: []i64) !void {
            const a = try rd.share(key);
            if (a.ctx == null) return;
            defer _ = mlx.mlx_array_free(a);
            var f64_or_u64 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f64_or_u64);
            try mlx.check(mlx.mlx_astype(&f64_or_u64, a, .uint64, rd.s));
            try mlx.check(mlx.mlx_array_eval(f64_or_u64));
            const n = @min(mlx.mlx_array_size(f64_or_u64), dst.len);
            if (mlx.mlx_array_data_uint64(f64_or_u64)) |ptr| {
                for (0..n) |i| dst[i] = @intCast(ptr[i]);
            }
        }
    }.call;

    try readI64Vec(r, try r.name(&nb, "layers.{d}.ple.ple_embedding.layer_multipliers", .{ple_phys}), &pl.hash.multipliers);
    try readI64Vec(r, try r.name(&nb, "layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{ple_phys}), &pl.hash.vocab_sizes);
    try readI64Vec(r, try r.name(&nb, "layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{ple_phys}), &pl.hash.vocab_offsets);

    // Table backend: prefer on-demand sharded pread (zero 14.1 GB GPU RAM!), else in-memory fallback (conformance fixture)
    if (try ple.openShardedTable(
        model_dir,
        r.prefix,
        ple_phys,
        pl.hash.head_dim,
        c.split_ngram_parts,
        c.quant.bits,
        c.quant.group_size,
    )) |sharded| {
        pl.table = .{ .sharded_pread = sharded };
        kit.log.info("[looped_qwen4_moe] PLE L{d}: on-demand pread ({d} shards, {d} files, {d}-bit g{d}, skipped {d} MB GPU RAM)\n", .{
            ple_phys, sharded.shards.len, sharded.fds.len, sharded.bits, sharded.group_size, sharded.total_disk_bytes / (1024 * 1024),
        });
    } else {
        const mem_k = try r.name(&nb, "layers.{d}.ple.ple_embedding.ngram_embedding.weight", .{ple_phys});
        const mem_w = try r.share(mem_k);
        if (mem_w.ctx != null) {
            try m.owned.own(mem_w);
            pl.table = .{ .in_memory = mem_w };
        }
    }

    pl.key_proj = try r.proj(try r.name(&nb, "layers.{d}.ple.key_proj", .{ple_phys}), c.ple_embed_dim);
    try m.owned.linear(pl.key_proj);
    pl.value_proj = try r.proj(try r.name(&nb, "layers.{d}.ple.value_proj", .{ple_phys}), c.ple_embed_dim);
    try m.owned.linear(pl.value_proj);

    pl.norm_key = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.ple.norm_key.weight", .{ple_phys}), r.trunk_zero_centered, false, true);
    pl.norm_query = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.ple.norm_query.weight", .{ple_phys}), r.trunk_zero_centered, false, true);
    pl.norm_conv = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.ple.norm_conv.weight", .{ple_phys}), r.trunk_zero_centered, false, true);

    var conv_w = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.ple.conv1d.weight", .{ple_phys}), false, false, false);
    const csh = mlx.getShape(conv_w);
    if (csh.len == 3 and csh[1] == 1 and csh[2] > 1) {
        var sw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sw);
        try mlx.check(mlx.mlx_swapaxes(&sw, conv_w, 1, 2, r.s));
        conv_w = try arr_util.materializedOwnedCopy(r.s, sw);
        try mlx.check(mlx.mlx_array_eval(conv_w));
        try m.owned.own(conv_w);
    }
    pl.conv_w = conv_w;
    return pl;
}

fn loadLayer(m: *Loaded, r: *const Reader, c: *const config.Config, i: u32, s: ops.Stream, allow_join: bool) !MoeLayer {
    var nb: [320]u8 = undefined;
    const attn_hc = try loadHcGate(r, &m.owned, try r.name(&nb, "layers.{d}.attn_hyper_connection", .{i}), true);
    const mlp_hc = try loadHcGate(r, &m.owned, try r.name(&nb, "layers.{d}.mlp_hyper_connection", .{i}), true);

    const mixer: Mixer = if (c.linear(i)) blk: {
        const hidden = c.hidden_size;
        const vd = c.linear_num_value_heads * c.linear_value_head_dim;
        var qkv = try r.proj(try r.name(&nb, "layers.{d}.linear_attn.in_proj_qkv", .{i}), hidden);
        var z = try r.proj(try r.name(&nb, "layers.{d}.linear_attn.in_proj_z", .{i}), hidden);
        var a = try r.proj(try r.name(&nb, "layers.{d}.linear_attn.in_proj_a", .{i}), hidden);
        var bb = try r.proj(try r.name(&nb, "layers.{d}.linear_attn.in_proj_b", .{i}), hidden);
        const out = try r.proj(try r.name(&nb, "layers.{d}.linear_attn.out_proj", .{i}), vd);
        const in_j = if (allow_join and qkv.s.ctx != null and z.s.ctx != null and a.s.ctx != null and bb.s.ctx != null)
            try joinRows(&m.owned, &.{ &qkv, &z, &a, &bb }, s)
        else
            Joined{};
        for ([_]Linear{ qkv, z, a, bb, out }) |l| try m.owned.linear(l);

        var conv_w = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.conv1d.weight", .{i}), false, false, false);
        const csh = mlx.getShape(conv_w);
        if (csh.len == 3 and csh[1] == 1 and csh[2] > 1) {
            var sw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sw);
            try mlx.check(mlx.mlx_swapaxes(&sw, conv_w, 1, 2, s));
            conv_w = try arr_util.materializedOwnedCopy(s, sw);
            try mlx.check(mlx.mlx_array_eval(conv_w));
            try m.owned.own(conv_w);
        }
        break :blk .{ .gdn = .{
            .qkv = qkv,
            .z = z,
            .a = a,
            .b = bb,
            .out = out,
            .in = in_j,
            .conv_w = conv_w,
            .A_log = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.A_log", .{i}), false, true, false),
            .dt_bias = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.dt_bias", .{i}), false, true, false),
            // linear_attn.norm.weight is ALWAYS 1-centered in HF/MLX checkpoints!
            .norm_w = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.linear_attn.norm.weight", .{i}), false, false, false),
            .geo = m.geo,
        } };
    } else blk: {
        const hidden = c.hidden_size;
        var q = try r.proj(try r.name(&nb, "layers.{d}.self_attn.q_proj", .{i}), hidden);
        var k = try r.proj(try r.name(&nb, "layers.{d}.self_attn.k_proj", .{i}), hidden);
        var v = try r.proj(try r.name(&nb, "layers.{d}.self_attn.v_proj", .{i}), hidden);
        const o = try r.proj(try r.name(&nb, "layers.{d}.self_attn.o_proj", .{i}), c.num_attention_heads * c.head_dim);
        const qkv = if (allow_join and q.s.ctx != null and k.s.ctx != null and v.s.ctx != null)
            try joinRows(&m.owned, &.{ &q, &k, &v }, s)
        else
            Joined{};
        for ([_]Linear{ q, k, v, o }) |l| try m.owned.linear(l);

        var idxr: QsaIndexer = .{};
        const idx_base = try r.name(&nb, "layers.{d}.self_attn.indexer.index_qk_proj", .{i});
        var probe_k: [340]u8 = undefined;
        if (r.has(try std.fmt.bufPrint(&probe_k, "{s}.weight", .{idx_base}))) {
            idxr.qk_proj = try r.proj(idx_base, hidden);
            try m.owned.linear(idxr.qk_proj);
            idxr.q_norm = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.indexer.q_layernorm.weight", .{i}), r.trunk_zero_centered, false, false);
            idxr.k_norm = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.indexer.k_layernorm.weight", .{i}), r.trunk_zero_centered, false, false);
            idxr.n_heads = @intCast(c.indexer_n_heads);
            idxr.head_dim = @intCast(c.indexer_head_dim);
            idxr.budget = @intCast(c.indexer_budget);
            idxr.ratio = @intCast(c.indexer_compress_ratio);
            idxr.rope_dims = m.attn_geo.rope_dims;
            idxr.rope_base = c.rope_theta;
            idxr.eps = c.rms_norm_eps;
        }

        break :blk .{ .attn = .{
            .q = q,
            .k = k,
            .v = v,
            .o = o,
            .q_norm = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.q_norm.weight", .{i}), r.trunk_zero_centered, false, false),
            .k_norm = try r.loadNorm(&m.owned, try r.name(&nb, "layers.{d}.self_attn.k_norm.weight", .{i}), r.trunk_zero_centered, false, false),
            .qkv = qkv,
            .indexer = idxr,
            .geo = m.attn_geo,
            .angles = &m.angles,
        } };
    };

    // SparseMoeBlock (256 experts top-8 + gated shared expert)
    const router = try r.proj(try r.name(&nb, "layers.{d}.mlp.gate", .{i}), c.hidden_size);
    try m.owned.linear(router);
    const gate_bk = try r.moeBank(try r.name(&nb, "layers.{d}.mlp.switch_mlp.gate_proj", .{i}), c.hidden_size);
    const up_bk = try r.moeBank(try r.name(&nb, "layers.{d}.mlp.switch_mlp.up_proj", .{i}), c.hidden_size);
    const down_bk = try r.moeBank(try r.name(&nb, "layers.{d}.mlp.switch_mlp.down_proj", .{i}), c.moe_intermediate_size);
    try m.owned.bank(gate_bk);
    try m.owned.bank(up_bk);
    try m.owned.bank(down_bk);

    const se_gate = try r.proj(try r.name(&nb, "layers.{d}.mlp.shared_expert.gate_proj", .{i}), c.hidden_size);
    const se_up = try r.proj(try r.name(&nb, "layers.{d}.mlp.shared_expert.up_proj", .{i}), c.hidden_size);
    const se_down = try r.proj(try r.name(&nb, "layers.{d}.mlp.shared_expert.down_proj", .{i}), c.shared_expert_intermediate_size);
    const se_logit = try r.proj(try r.name(&nb, "layers.{d}.mlp.shared_expert_gate", .{i}), c.hidden_size);
    for ([_]Linear{ se_gate, se_up, se_down, se_logit }) |l| try m.owned.linear(l);

    return .{
        .attn_hc = attn_hc,
        .mixer = mixer,
        .mlp_hc = mlp_hc,
        .mlp = .{
            .router = router,
            .route = .softmax,
            .gate = gate_bk,
            .up = up_bk,
            .down = down_bk,
            .shared = .{
                .gate = se_gate,
                .up = se_up,
                .down = se_down,
                .gate_logit = se_logit,
            },
            .top_k = @intCast(c.num_experts_per_tok),
            .experts = @intCast(c.num_experts),
        },
        .has_ple = c.ple_layer_phys >= 0 and @as(i32, @intCast(i)) == c.ple_layer_phys,
    };
}

fn attachLoraFromSource(
    lin: *Linear,
    owned: *Owned,
    r: *const Reader,
    override_map: ?mlx.mlx_map_string_to_array,
    key_prefix: []const u8,
    scale: f32,
    act: mlx.mlx_dtype,
) !bool {
    if (scale == 0.0) return false;
    var kb: [320]u8 = undefined;
    const ka = try std.fmt.bufPrint(&kb, "{s}.a_t", .{key_prefix});
    const raw_a = if (override_map) |om| Reader.shareFromMap(om, ka) else try r.share(ka);
    if (raw_a.ctx == null) return false;
    errdefer _ = mlx.mlx_array_free(raw_a);

    const kb_eff = try std.fmt.bufPrint(&kb, "{s}.b_eff_t", .{key_prefix});
    var raw_b = if (override_map) |om| Reader.shareFromMap(om, kb_eff) else try r.share(kb_eff);
    if (raw_b.ctx == null) {
        const kb_alt = try std.fmt.bufPrint(&kb, "{s}.b_t", .{key_prefix});
        raw_b = if (override_map) |om| Reader.shareFromMap(om, kb_alt) else try r.share(kb_alt);
    }
    if (raw_b.ctx == null) {
        _ = mlx.mlx_array_free(raw_a);
        return false;
    }
    errdefer _ = mlx.mlx_array_free(raw_b);

    const a_arr = if (mlx.mlx_array_dtype(raw_a) == act) blk: {
        try mlx.check(mlx.mlx_array_eval(raw_a));
        break :blk raw_a;
    } else blk: {
        var c_a = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(c_a);
        try mlx.check(mlx.mlx_astype(&c_a, raw_a, act, r.s));
        try mlx.check(mlx.mlx_array_eval(c_a));
        _ = mlx.mlx_array_free(raw_a);
        break :blk c_a;
    };
    try owned.own(a_arr);

    const b_arr = if (mlx.mlx_array_dtype(raw_b) == act) blk: {
        try mlx.check(mlx.mlx_array_eval(raw_b));
        break :blk raw_b;
    } else blk: {
        var c_b = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(c_b);
        try mlx.check(mlx.mlx_astype(&c_b, raw_b, act, r.s));
        try mlx.check(mlx.mlx_array_eval(c_b));
        _ = mlx.mlx_array_free(raw_b);
        break :blk c_b;
    };
    try owned.own(b_arr);

    if (lin.lora_count >= lin.lora_refs.len) return error.TooManyLoras;
    lin.lora_refs[lin.lora_count] = .{ .at = a_arr, .bt = b_arr, .scale = scale };
    lin.lora_count += 1;
    return true;
}

fn attachSidecarLora(
    lin: *Linear,
    owned: *Owned,
    r: *const Reader,
    key_prefix: []const u8,
    act: mlx.mlx_dtype,
) !bool {
    return attachLoraFromSource(lin, owned, r, null, key_prefix, 1.0, act);
}

fn attachTrackedLora(
    lin: *Linear,
    owned: *Owned,
    router: *LoraRouter,
    r: *const Reader,
    src_map: mlx.mlx_map_string_to_array,
    key_prefix: []const u8,
    scale: f32,
    bank: LoraBank,
    act: mlx.mlx_dtype,
) !bool {
    const ok = try attachLoraFromSource(lin, owned, r, src_map, key_prefix, scale, act);
    if (ok) {
        try router.handles.append(gpa, .{
            .lin = lin,
            .ref_idx = lin.lora_count - 1,
            .base_scale = scale,
            .bank = bank,
        });
    }
    return ok;
}

fn attachLayerExtraLoras(
    L: *MoeLayer,
    owned: *Owned,
    router: *LoraRouter,
    r: *const Reader,
    src_map: mlx.mlx_map_string_to_array,
    layer_prefix: []const u8,
    scale: f32,
    bank: LoraBank,
    can_backup_join: bool,
    act: mlx.mlx_dtype,
) !u32 {
    if (src_map.ctx == null or scale == 0.0) return 0;
    var count: u32 = 0;
    var kb: [320]u8 = undefined;
    switch (L.mixer) {
        .gdn => |*gd| {
            var any_in = false;
            if (try attachTrackedLora(&gd.qkv, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_qkv", .{layer_prefix}), scale, bank, act)) { any_in = true; count += 1; }
            if (try attachTrackedLora(&gd.z, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_z", .{layer_prefix}), scale, bank, act)) { any_in = true; count += 1; }
            if (try attachTrackedLora(&gd.a, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_a", .{layer_prefix}), scale, bank, act)) { any_in = true; count += 1; }
            if (try attachTrackedLora(&gd.b, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_b", .{layer_prefix}), scale, bank, act)) { any_in = true; count += 1; }
            if (any_in) {
                if (can_backup_join and gd.in.built()) {
                    try router.joined_backups.append(gpa, .{ .mixer = &L.mixer, .saved_in = gd.in });
                }
                gd.in = .{};
            }
            if (try attachTrackedLora(&gd.out, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj", .{layer_prefix}), scale, bank, act)) { count += 1; }
        },
        .attn => |*at| {
            var any_qkv = false;
            if (try attachTrackedLora(&at.q, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_proj", .{layer_prefix}), scale, bank, act)) { any_qkv = true; count += 1; }
            if (try attachTrackedLora(&at.k, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj", .{layer_prefix}), scale, bank, act)) { any_qkv = true; count += 1; }
            if (try attachTrackedLora(&at.v, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.self_attn.v_proj", .{layer_prefix}), scale, bank, act)) { any_qkv = true; count += 1; }
            if (any_qkv) {
                if (can_backup_join and at.qkv.built()) {
                    try router.joined_backups.append(gpa, .{ .mixer = &L.mixer, .saved_qkv = at.qkv });
                }
                at.qkv = .{};
            }
            if (try attachTrackedLora(&at.o, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj", .{layer_prefix}), scale, bank, act)) { count += 1; }
        },
    }
    if (try attachTrackedLora(&L.mlp.router, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.mlp.gate", .{layer_prefix}), scale, bank, act)) { count += 1; }
    if (L.mlp.shared) |*se| {
        if (try attachTrackedLora(&se.gate, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.gate_proj", .{layer_prefix}), scale, bank, act)) { count += 1; }
        if (try attachTrackedLora(&se.up, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.up_proj", .{layer_prefix}), scale, bank, act)) { count += 1; }
        if (try attachTrackedLora(&se.down, owned, router, r, src_map, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.down_proj", .{layer_prefix}), scale, bank, act)) { count += 1; }
    }
    return count;
}

fn mirrorLayerExtraHandles(router: *LoraRouter, pass0: *const MoeLayer, extra: *MoeLayer) !void {
    const mirrorOne = struct {
        fn call(rt: *LoraRouter, src: *const Linear, dst: *Linear, prev_len: usize) !void {
            for (0..prev_len) |i| {
                const h = rt.handles.items[i];
                if (h.lin == src) {
                    try rt.handles.append(gpa, .{
                        .lin = dst,
                        .ref_idx = h.ref_idx,
                        .base_scale = h.base_scale,
                        .bank = h.bank,
                    });
                }
            }
        }
    }.call;
    const prev_len = router.handles.items.len;
    switch (pass0.mixer) {
        .gdn => |*p0| {
            const ex = &extra.mixer.gdn;
            try mirrorOne(router, &p0.qkv, &ex.qkv, prev_len);
            try mirrorOne(router, &p0.z, &ex.z, prev_len);
            try mirrorOne(router, &p0.a, &ex.a, prev_len);
            try mirrorOne(router, &p0.b, &ex.b, prev_len);
            try mirrorOne(router, &p0.out, &ex.out, prev_len);
        },
        .attn => |*p0| {
            const ex = &extra.mixer.attn;
            try mirrorOne(router, &p0.q, &ex.q, prev_len);
            try mirrorOne(router, &p0.k, &ex.k, prev_len);
            try mirrorOne(router, &p0.v, &ex.v, prev_len);
            try mirrorOne(router, &p0.o, &ex.o, prev_len);
        },
    }
    try mirrorOne(router, &pass0.mlp.router, &extra.mlp.router, prev_len);
    if (pass0.mlp.shared) |*p0se| if (extra.mlp.shared) |*exse| {
        try mirrorOne(router, &p0se.gate, &exse.gate, prev_len);
        try mirrorOne(router, &p0se.up, &exse.up, prev_len);
        try mirrorOne(router, &p0se.down, &exse.down, prev_len);
    };
}

fn attachLayerSteering(L: *MoeLayer, owned: *Owned, r: *const Reader, lid: u32, scale: f32) !bool {
    if (r.steer_map.ctx == null or scale == 0.0) return false;
    var kb: [256]u8 = undefined;
    const hc: c_int = @intCast(r.c.hc_count);
    const h: c_int = @intCast(r.c.hidden_size);
    var attached = false;
    const ab_raw = Reader.shareFromMap(r.steer_map, try std.fmt.bufPrint(&kb, "ablate.layers.{d}.dir", .{lid}));
    if (ab_raw.ctx != null) {
        defer _ = mlx.mlx_array_free(ab_raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const v4 = try g.reshape(try g.astype(ab_raw, .float32), &.{ hc, h });
        const out = g.escape(v4);
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try owned.own(out);
        L.steering.ablate_dir = out;
        L.steering.scale = scale;
        attached = true;
    }
    const st_raw = Reader.shareFromMap(r.steer_map, try std.fmt.bufPrint(&kb, "steer.layers.{d}.delta", .{lid}));
    if (st_raw.ctx != null) {
        defer _ = mlx.mlx_array_free(st_raw);
        var g = Graph.init(gpa, r.s);
        defer g.deinit();
        const v4 = try g.reshape(try g.astype(st_raw, .float32), &.{ hc, h });
        const out = g.escape(v4);
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        try owned.own(out);
        L.steering.steer_delta = out;
        L.steering.scale = scale;
        attached = true;
    }
    return attached;
}

fn attachLayerSidecarLoras(
    L: *MoeLayer,
    owned: *Owned,
    r: *const Reader,
    layer_prefix: []const u8,
    act: mlx.mlx_dtype,
) !u32 {
    var count: u32 = 0;
    var kb: [320]u8 = undefined;

    switch (L.mixer) {
        .gdn => |*gd| {
            var any_in = false;
            if (try attachSidecarLora(&gd.qkv, owned, r, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_qkv", .{layer_prefix}), act)) {
                any_in = true;
                count += 1;
            }
            if (try attachSidecarLora(&gd.z, owned, r, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_z", .{layer_prefix}), act)) {
                any_in = true;
                count += 1;
            }
            if (try attachSidecarLora(&gd.a, owned, r, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_a", .{layer_prefix}), act)) {
                any_in = true;
                count += 1;
            }
            if (try attachSidecarLora(&gd.b, owned, r, try std.fmt.bufPrint(&kb, "{s}.linear_attn.in_proj_b", .{layer_prefix}), act)) {
                any_in = true;
                count += 1;
            }
            // Clear joined input projection when any input proj carries LoRA so GDN runs individual Linear.forward + lora_refs!
            if (any_in) gd.in = .{};
            if (try attachSidecarLora(&gd.out, owned, r, try std.fmt.bufPrint(&kb, "{s}.linear_attn.out_proj", .{layer_prefix}), act)) {
                count += 1;
            }
        },
        .attn => |*at| {
            var any_qkv = false;
            if (try attachSidecarLora(&at.q, owned, r, try std.fmt.bufPrint(&kb, "{s}.self_attn.q_proj", .{layer_prefix}), act)) {
                any_qkv = true;
                count += 1;
            }
            if (try attachSidecarLora(&at.k, owned, r, try std.fmt.bufPrint(&kb, "{s}.self_attn.k_proj", .{layer_prefix}), act)) {
                any_qkv = true;
                count += 1;
            }
            if (try attachSidecarLora(&at.v, owned, r, try std.fmt.bufPrint(&kb, "{s}.self_attn.v_proj", .{layer_prefix}), act)) {
                any_qkv = true;
                count += 1;
            }
            if (any_qkv) at.qkv = .{};
            if (try attachSidecarLora(&at.o, owned, r, try std.fmt.bufPrint(&kb, "{s}.self_attn.o_proj", .{layer_prefix}), act)) {
                count += 1;
            }
        },
    }

    // MoE router LoRA (`mlp.gate.lora_proj.{a_t,b_eff_t}` or fallback `mlp.gate.{a_t,b_eff_t}`)
    if (try attachSidecarLora(&L.mlp.router, owned, r, try std.fmt.bufPrint(&kb, "{s}.mlp.gate.lora_proj", .{layer_prefix}), act)) {
        count += 1;
    } else if (try attachSidecarLora(&L.mlp.router, owned, r, try std.fmt.bufPrint(&kb, "{s}.mlp.gate", .{layer_prefix}), act)) {
        count += 1;
    }

    // SharedExpert LoRAs
    if (L.mlp.shared) |*se| {
        if (try attachSidecarLora(&se.gate, owned, r, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.gate_proj", .{layer_prefix}), act)) {
            count += 1;
        }
        if (try attachSidecarLora(&se.up, owned, r, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.up_proj", .{layer_prefix}), act)) {
            count += 1;
        }
        if (try attachSidecarLora(&se.down, owned, r, try std.fmt.bufPrint(&kb, "{s}.mlp.shared_expert.down_proj", .{layer_prefix}), act)) {
            count += 1;
        }
    }
    return count;
}

fn loadSidecarGateF32(
    r: *const Reader,
    owned: *Owned,
    primary_key: []const u8,
    fallback_key: []const u8,
    apply_tanh: bool,
    one_plus_tanh: bool,
    hc: c_int,
    h: c_int,
) !Array {
    var used_primary = false;
    var raw = try r.share(primary_key);
    if (raw.ctx != null) {
        used_primary = true;
    } else {
        raw = try r.need(fallback_key);
    }
    defer _ = mlx.mlx_array_free(raw);

    var g = Graph.init(gpa, r.s);
    defer g.deinit();
    var cur = try g.reshape(try g.astype(raw, .float32), &.{ hc, h });
    if (!used_primary) {
        if (one_plus_tanh) {
            cur = try g.addScalar(try g.tanh(try g.addScalar(cur, -1.0)), 1.0);
        } else if (apply_tanh) {
            cur = try g.tanh(cur);
        }
    }
    const out = g.escape(cur);
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    try owned.own(out);
    return out;
}

fn loadModel(ctx: *const abi.LoadCtx) !*Loaded {
    const c = config.of(ctx.parsed);
    const src = ctx.weights orelse return error.MissingWeightsSource;
    const prefix = probePrefix(src) orelse return error.MissingWeight;
    const s = mlx.gpuStream();
    const act: mlx.mlx_dtype = .bfloat16;

    var r: Reader = .{ .src = src, .prefix = prefix, .c = c, .s = s };
    r.openSidecar(ctx.model_dir.slice());
    defer r.close();
    try r.detectTrunkNormConvention();

    const m = try gpa.create(Loaded);
    errdefer gpa.destroy(m);
    const rot_dims: c_int = @intFromFloat(@round(@as(f32, @floatFromInt(c.head_dim)) * c.partial_rotary_factor));
    m.* = .{
        .caps = ctx.parsed.caps,
        .geo = .{
            .hk = @intCast(c.linear_num_key_heads),
            .hv = @intCast(c.linear_num_value_heads),
            .dk = @intCast(c.linear_key_head_dim),
            .dv = @intCast(c.linear_value_head_dim),
            .kernel = @intCast(c.linear_conv_kernel_dim),
            .state = .float32,
            .qk_eps = 1e-6,
            .sigmoid_gate = c.sigmoid_gate,
            .arch = "qwen4_exp",
            .q_scale = .{ .ctx = null },
            .k_scale = .{ .ctx = null },
            .ones = .{ .ctx = null },
        },
        .attn_geo = .{
            .heads = @intCast(c.num_attention_heads),
            .kv_heads = @intCast(c.num_key_value_heads),
            .head_dim = @intCast(c.head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
            .rope_dims = if (rot_dims > 0) rot_dims else @intCast(c.head_dim),
            .rope_base = c.rope_theta,
        },
        .base = .{
            .weights = undefined,
            .shared = Shared.init(c.rms_norm_eps, c.rms_norm_eps),
            .a = gpa,
            .s = s,
            .placeholders = ctx.parsed.placeholder_ids,
            .row_exact = .off,
        },
    };
    errdefer m.release();

    try gdn.consts(&m.geo, act, s);
    if (!mlx.noGpuBackend() and mlx.streamIsGpu(s)) {
        m.geo.gate_fn = gdn.compileGate(m.geo.state, s);
    }

    if (c.ple_layer_phys >= 0) {
        m.ple_layer = try loadPle(m, &r, c, ctx.model_dir.slice(), @intCast(c.ple_layer_phys), act);
    }

    const lp = c.loop;
    const n_pre: usize = lp.core_start;
    const n_core: usize = lp.core_end - lp.core_start;
    const n_coda: usize = c.num_hidden_layers - lp.core_end;
    const n_extra: usize = lp.num_passes - 1;

    // Prelude & Pass-0 Core can safely join QKV/GDN-in projections; extra core & adapted coda clear joins when LoRA attaches.
    var total_extra_loras: u32 = 0;
    var total_code_loras: u32 = 0;
    var total_steering: u32 = 0;
    var eb: [256]u8 = undefined;
    const n_coda_lora_planned: usize = if (n_extra > 0) @min(lp.coda_lora_layers, n_coda) else 0;

    m.prelude = try gpa.alloc(MoeLayer, n_pre);
    for (m.prelude, 0..) |*L, i| {
        const lid: u32 = @intCast(i);
        L.* = try loadLayer(m, &r, c, lid, s, true);
        const pfx = try std.fmt.bufPrint(&eb, "extra.layers.{d}", .{lid});
        total_extra_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.svd_map, pfx, lp.extra_lora_scale, .trunk, true, act);
        total_code_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.code_svd_map, pfx, lp.code_lora_scale, .code, true, act);
        if (try attachLayerSteering(L, &m.owned, &r, lid, lp.steering_scale)) total_steering += 1;
    }

    m.core_pass0 = try gpa.alloc(MoeLayer, n_core);
    for (m.core_pass0, 0..) |*L, j| {
        const lid: u32 = @intCast(n_pre + j);
        L.* = try loadLayer(m, &r, c, lid, s, true);
        const pfx = try std.fmt.bufPrint(&eb, "extra.layers.{d}", .{lid});
        total_extra_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.svd_map, pfx, lp.extra_lora_scale, .trunk, true, act);
        total_code_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.code_svd_map, pfx, lp.code_lora_scale, .code, true, act);
        if (try attachLayerSteering(L, &m.owned, &r, lid, lp.steering_scale)) total_steering += 1;
    }

    m.coda = try gpa.alloc(MoeLayer, n_coda);
    for (m.coda, 0..) |*L, k| {
        const lid: u32 = @intCast(lp.core_end + k);
        L.* = try loadLayer(m, &r, c, lid, s, true);
        const can_backup = (k >= n_coda_lora_planned);
        const pfx = try std.fmt.bufPrint(&eb, "extra.layers.{d}", .{lid});
        total_extra_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.svd_map, pfx, lp.extra_lora_scale, .trunk, can_backup, act);
        total_code_loras += try attachLayerExtraLoras(L, &m.owned, &m.lora_router, &r, r.code_svd_map, pfx, lp.code_lora_scale, .code, can_backup, act);
        if (try attachLayerSteering(L, &m.owned, &r, lid, lp.steering_scale)) total_steering += 1;
    }
    m.lora_router.has_code_bank = (total_code_loras > 0);

    var ws_entry: ?HCWorkspaceEntry = null;
    var total_loras: u32 = 0;
    var total_mixers: u32 = 0;
    const delta_rms_match = if (r.sidecar_meta.loaded) r.sidecar_meta.delta_rms_match else lp.delta_rms_match;
    const s_hat_rms_match = if (r.sidecar_meta.loaded) r.sidecar_meta.s_hat_rms_match else lp.s_hat_rms_match;
    const mixer_layer_tap = if (r.sidecar_meta.loaded) r.sidecar_meta.mixer_layer_tap else lp.mixer_layer_tap;
    const gates_prefolded = r.sidecar_meta.gates_prefolded_tanh or r.sidecar_meta.sushi_compat;

    if (n_extra > 0) {
        const hc_i: c_int = @intCast(c.hc_count);
        const h_i: c_int = @intCast(c.hidden_size);

        // Auto-detect sidecar norm centering (0-centered in mlx_rlvr_t3 vs 1-centered in synthetic tests)
        const probe_ns = try r.need("workspace_entry.norm_s.weight");
        const sidecar_zero_centered = blk: {
            defer _ = mlx.mlx_array_free(probe_ns);
            break :blk (try Reader.arrayMedianF32(probe_ns, s)) < 0.5;
        };

        const ws_ns = try r.loadNorm(&m.owned, "workspace_entry.norm_s.weight", sidecar_zero_centered, true, true);
        const ws_na = try r.loadNorm(&m.owned, "workspace_entry.norm_a.weight", sidecar_zero_centered, true, true);
        const ws_ea = try r.loadNorm(&m.owned, "workspace_entry.entry_a_t", false, false, false);
        const ws_eb = try r.loadNorm(&m.owned, "workspace_entry.entry_b_t", false, false, false);

        m.ws_passes = try gpa.alloc(WorkspacePass, n_extra);
        m.core_extra = try gpa.alloc([]MoeLayer, n_extra);
        @memset(m.core_extra, &.{});
        m.mixers = try gpa.alloc([]?HCCrossPassMixer, n_extra);
        @memset(m.mixers, &.{});

        var kb1: [256]u8 = undefined;
        var kb2: [256]u8 = undefined;
        for (0..n_extra) |p_idx| {
            const p_num = p_idx + 1;
            const gs_k = try std.fmt.bufPrint(&kb1, "pass.{d}.workspace_entry.gs_tanh", .{p_num});
            const gs_tanh = try loadSidecarGateF32(&r, &m.owned, gs_k, gs_k, false, false, hc_i, h_i);

            const gm_tanh_k = try std.fmt.bufPrint(&kb1, "pass.{d}.workspace_entry.gm_tanh", .{p_num});
            const gm_raw_k = try std.fmt.bufPrint(&kb2, "pass.{d}.workspace_entry.gm", .{p_num});
            const gm_eff = try loadSidecarGateF32(&r, &m.owned, gm_tanh_k, gm_raw_k, delta_rms_match and !gates_prefolded, false, hc_i, h_i);

            m.ws_passes[p_idx] = .{ .gs_tanh = gs_tanh, .gm_eff = gm_eff };
            m.core_extra[p_idx] = try gpa.alloc(MoeLayer, n_core);
            m.mixers[p_idx] = try gpa.alloc(?HCCrossPassMixer, n_core);
            @memset(m.mixers[p_idx], null);
        }
        ws_entry = .{
            .norm_s = ws_ns,
            .norm_a = ws_na,
            .entry_a_t = ws_ea,
            .entry_b_t = ws_eb,
            .passes = m.ws_passes,
            .s_hat_rms_match = s_hat_rms_match,
            .delta_rms_match = delta_rms_match,
        };

        // Load CrossPassMixers & attach per-pass Core LoRAs
        for (0..n_core) |j| {
            const lid: u32 = @intCast(n_pre + j);
            const mn_k = try std.fmt.bufPrint(&kb1, "mixer.{d}.norm.weight", .{lid});
            const has_mx = r.has(mn_k) and lp.hasMixer(lid);
            var mn: Array = .{};
            var ma: Array = .{};
            var mb: Array = .{};
            if (has_mx) {
                mn = try r.loadNorm(&m.owned, mn_k, sidecar_zero_centered, true, true);
                ma = try r.loadNorm(&m.owned, try std.fmt.bufPrint(&kb1, "mixer.{d}.mix_a_t", .{lid}), false, false, false);
                mb = try r.loadNorm(&m.owned, try std.fmt.bufPrint(&kb1, "mixer.{d}.mix_b_t", .{lid}), false, false, false);
                total_mixers += 1;
            }
            for (0..n_extra) |p_idx| {
                const p_num = p_idx + 1;
                if (has_mx) {
                    const dk_t = try std.fmt.bufPrint(&kb1, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p_num, lid });
                    const dk_r = try std.fmt.bufPrint(&kb2, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p_num, lid });
                    const one_dk = try loadSidecarGateF32(&r, &m.owned, dk_t, dk_r, false, delta_rms_match and !gates_prefolded, hc_i, h_i);

                    const g_t = try std.fmt.bufPrint(&kb1, "pass.{d}.mixer.{d}.gamma_tanh", .{ p_num, lid });
                    const g_r = try std.fmt.bufPrint(&kb2, "pass.{d}.mixer.{d}.gamma", .{ p_num, lid });
                    const g_eff = try loadSidecarGateF32(&r, &m.owned, g_t, g_r, delta_rms_match and !gates_prefolded, false, hc_i, h_i);

                    m.mixers[p_idx][j] = .{
                        .norm = mn,
                        .mix_a_t = ma,
                        .mix_b_t = mb,
                        .one_plus_dk = one_dk,
                        .gamma_eff = g_eff,
                        .delta_rms_match = delta_rms_match,
                    };
                }
                m.core_extra[p_idx][j] = m.core_pass0[j];
                try mirrorLayerExtraHandles(&m.lora_router, &m.core_pass0[j], &m.core_extra[p_idx][j]);
                const pfx = try std.fmt.bufPrint(&kb1, "pass.{d}.layers.{d}", .{ p_num, lid });
                total_loras += try attachLayerSidecarLoras(&m.core_extra[p_idx][j], &m.owned, &r, pfx, act);
            }
        }

        // Attach Early Coda LoRAs (`coda.layers.{lid}.*`)
        const n_coda_lora = @min(lp.coda_lora_layers, n_coda);
        for (0..n_coda_lora) |k| {
            const lid: u32 = @intCast(lp.core_end + k);
            const pfx = try std.fmt.bufPrint(&kb1, "coda.layers.{d}", .{lid});
            total_loras += try attachLayerSidecarLoras(&m.coda[k], &m.owned, &r, pfx, act);
        }
    }

    var nb: [256]u8 = undefined;
    const embed = try r.tableAt(try r.name(&nb, "embed_tokens", .{}), c.hidden_size);
    try m.owned.linear(embed);
    const final_hc = try loadHcGate(&r, &m.owned, try r.name(&nb, "hyper_connection_mixer", .{}), false);

    var head: Linear = blk: {
        const nested = if (std.mem.eql(u8, prefix, "language_model.model")) "language_model" else prefix;
        var hb: [160]u8 = undefined;
        for ([_][]const u8{ try std.fmt.bufPrint(&hb, "{s}.lm_head", .{nested}), "lm_head" }) |base_k| {
            var kb_w: [192]u8 = undefined;
            if (r.has(try std.fmt.bufPrint(&kb_w, "{s}.weight", .{base_k}))) {
                const hd = try r.tableAt(base_k, c.hidden_size);
                try m.owned.linear(hd);
                break :blk hd;
            }
        }
        if (!c.tie_word_embeddings) return error.MissingWeight;
        break :blk embed;
    };
    const has_lm_head_lora = if (r.svd_map.ctx != null and lp.lm_head_lora_scale != 0.0)
        try attachLoraFromSource(&head, &m.owned, &r, r.svd_map, "extra.lm_head", lp.lm_head_lora_scale, act)
    else
        false;

    m.base.weights = .{
        .embed = .{ .table = embed, .hidden = @intCast(c.hidden_size), .act = act },
        .ple_layer = if (m.ple_layer != null) &m.ple_layer.? else null,
        .prelude = m.prelude,
        .core_pass0 = m.core_pass0,
        .core_extra = m.core_extra,
        .coda = m.coda,
        .workspace_entry = ws_entry,
        .mixers = m.mixers,
        .final_hc = final_hc,
        .head = head,
        .hc_count = @intCast(c.hc_count),
        .hidden_size = @intCast(c.hidden_size),
        .mixer_layer_tap = mixer_layer_tap,
        .loop_cd_omega = lp.loop_cd_omega,
        .loop_cd_ref_pass = lp.loop_cd_ref_pass,
        .loop_cd_rms_match = lp.loop_cd_rms_match,
        .loop_cd_per_stream = lp.loop_cd_per_stream,
        .auto_thai_omega = lp.auto_thai_omega,
        .dflash_tap_mode = lp.dflash_tap_mode,
        .dynamic_t_mode = lp.dynamic_t_mode,
        .dynamic_t_min_tokens = lp.dynamic_t_min_tokens,
        .dynamic_lora_mode = lp.dynamic_lora_mode,
        .first_extra_attn_slot = blk_es: {
            if (m.core_extra.len == 0) break :blk_es null;
            const base_slot: u32 = @intCast(m.prelude.len + m.core_pass0.len);
            for (0..m.core_pass0.len) |j| {
                const s_idx: u32 = base_slot + @as(u32, @intCast(j));
                if (!c.linearSlot(s_idx)) break :blk_es s_idx;
            }
            break :blk_es null;
        },
        .num_phys_layers = c.num_hidden_layers,
        .slot_runtimes = &m.slot_runtimes,
        .lora_router = &m.lora_router,
        .active = &m.active_meta,
    };
    // Register lm_head dynamic handle AFTER m.base.weights.head is in its final heap location!
    if (has_lm_head_lora) {
        try m.lora_router.handles.append(gpa, .{
            .lin = &m.base.weights.head,
            .ref_idx = m.base.weights.head.lora_count - 1,
            .base_scale = lp.lm_head_lora_scale,
            .bank = .lm_head,
        });
    }
    // If code bank loaded under static mode, keep it off by default until dynamic router enables it.
    if (m.lora_router.has_code_bank and lp.dynamic_lora_mode == 0) {
        m.lora_router.apply(true, false, true);
    }

    kit.log.info("[looped_qwen4_moe] loaded: T={d}, core={d}..{d}, slots={d}, trunk_delta_norm={}, mixers={d}, loop_loras={d}, extra_svd_loras={d} (scale={d:.2}), code_svd_loras={d} (scale={d:.2}), lm_head_lora={} (scale={d:.2}), steering={d}, omega={d:.3}, ref={d}, auto_thai={}, dflash_tap={d}, dyn_t={d} (min_tok={d}), dyn_lora={d} (handles={d}, fused_backups={d})\n", .{
        lp.num_passes,
        lp.core_start,
        lp.core_end,
        c.cacheLayers(),
        r.trunk_zero_centered,
        total_mixers,
        total_loras,
        total_extra_loras,
        lp.extra_lora_scale,
        total_code_loras,
        lp.code_lora_scale,
        has_lm_head_lora,
        lp.lm_head_lora_scale,
        total_steering,
        lp.loop_cd_omega,
        lp.loop_cd_ref_pass,
        lp.auto_thai_omega,
        lp.dflash_tap_mode,
        lp.dynamic_t_mode,
        lp.dynamic_t_min_tokens,
        lp.dynamic_lora_mode,
        m.lora_router.handles.items.len,
        m.lora_router.joined_backups.items.len,
    });
    return m;
}

pub fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return loadModel(ctx) catch |e| {
        out.* = switch (e) {
            error.MissingWeight => Verdict.refuse(.failed, "MissingWeight"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

pub fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    m.release();
    gpa.destroy(m);
}

pub fn releaseSlot(mp: *anyopaque, slot_id: u32) callconv(.c) void {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (m.ple_layer) |*pl| pl.releaseSlot(slot_id);
    if (m.slot_runtimes.fetchRemove(slot_id)) |kv| {
        var rt = kv.value;
        rt.deinit();
    }
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "looped_qwen4_moe: forward mode not declared");
    m.active_meta = .{
        .host_tokens = f.tokens.slice(),
        .slot_ids = f.slots.slice(),
        .mode = f.mode,
    };
    defer m.active_meta = .{};
    return run_mod.tableForward(LoopedQwen4Moe, &m.base, f, out);
}

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) Verdict {
    const m: *Loaded = @ptrCast(@alignCast(mp));
    const lin: *const Linear = switch (which) {
        .embed => &m.base.weights.embed.table,
        .head => &m.base.weights.head,
    };
    if (lin.w.ctx == null) return Verdict.refuse(.unsupported, "looped_qwen4_moe: missing trunk weight");
    out.* = .{ .w = .{ .ctx = lin.w.ctx }, .scales = .{ .ctx = lin.s.ctx }, .biases = .{ .ctx = lin.b.ctx } };
    if (lin.s.ctx != null) {
        out.bits = @intCast(lin.bits);
        out.group_size = lin.group_size;
    }
    return .ok;
}

// ── Conformance fixture (`mlx-serve plugin check`) ──

pub fn conformanceFixture(a: std.mem.Allocator) anyerror!kit.sdk.fixture.Fixture {
    const fx = kit.sdk.fixture;
    const h: usize = 64;
    const hc: usize = 4;
    const hc_h: usize = hc * h; // 256
    const hc_lr: usize = 32;
    const vocab: usize = 260;
    const heads: usize = 2;
    const kv_heads: usize = 1;
    const hd: usize = 32;
    const hk: usize = 1;
    const hv: usize = 2;
    const dk: usize = 32;
    const dv: usize = 32;
    const conv: usize = 2 * hk * dk + hv * dv; // 128
    const experts: usize = 4;
    const inter: usize = 32;
    const se_inter: usize = 32;
    const rank: usize = 8;
    const ple_dim: usize = 64;
    const ple_heads: usize = 4; // (ngram_size=3 - 1) * heads_per_ngram=2 = 4 -> head_dim=16
    const ple_hd: usize = ple_dim / ple_heads;
    const ple_rows: usize = 64;

    const put = struct {
        fn call(alloc: std.mem.Allocator, list: *std.ArrayList(fx.Tensor), seed: *u64, name: []const u8, shape: []const u64, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const data = try alloc.alloc(f32, n);
            for (data) |*v| {
                seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
                const u = @as(f32, @floatFromInt(seed.* >> 40)) / @as(f32, @floatFromInt(@as(u64, 1) << 24));
                v.* = (u * 2.0 - 1.0) * scale;
            }
            try list.append(alloc, .{ .name = name, .shape = try alloc.dupe(u64, shape), .data = data });
        }
    }.call;

    const ones_hc = try a.alloc(f32, hc_h);
    @memset(ones_hc, 1.0);
    const ones_h = try a.alloc(f32, h);
    @memset(ones_h, 1.0);
    const zeros_hc = try a.alloc(f32, hc_h);
    @memset(zeros_hc, 0.0);

    var tensors: std.ArrayList(fx.Tensor) = .empty;
    var seed: u64 = 0x51A7A40E;

    try put(a, &tensors, &seed, "model.embed_tokens.weight", &.{ vocab, h }, 0.15);
    try put(a, &tensors, &seed, "lm_head.weight", &.{ vocab, h }, 0.15);

    // Final hyper_connection_mixer
    try tensors.append(a, .{ .name = "model.hyper_connection_mixer.hc_norm.weight", .shape = &.{hc_h}, .data = ones_hc });
    try put(a, &tensors, &seed, "model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ hc_lr, hc_h }, 0.1);
    try put(a, &tensors, &seed, "model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_h, hc_lr }, 0.1);

    const L = struct {
        fn n(alloc: std.mem.Allocator, i: usize, suf: []const u8) ![]const u8 {
            return std.fmt.allocPrint(alloc, "model.layers.{d}.{s}", .{ i, suf });
        }
    };

    for (0..4) |i| {
        // Attention & MLP Hyper-Connections
        try tensors.append(a, .{ .name = try L.n(a, i, "attn_hyper_connection.hc_norm.weight"), .shape = &.{hc_h}, .data = ones_hc });
        try put(a, &tensors, &seed, try L.n(a, i, "attn_hyper_connection.input_mix_weight_down.weight"), &.{ hc_lr, hc_h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "attn_hyper_connection.input_mix_weight_up.weight"), &.{ hc_h, hc_lr }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "attn_hyper_connection.block_inject_weight.weight"), &.{ hc, hc_h }, 0.1);

        try tensors.append(a, .{ .name = try L.n(a, i, "mlp_hyper_connection.hc_norm.weight"), .shape = &.{hc_h}, .data = ones_hc });
        try put(a, &tensors, &seed, try L.n(a, i, "mlp_hyper_connection.input_mix_weight_down.weight"), &.{ hc_lr, hc_h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp_hyper_connection.input_mix_weight_up.weight"), &.{ hc_h, hc_lr }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp_hyper_connection.block_inject_weight.weight"), &.{ hc, hc_h }, 0.1);

        // PLE on layer 0 (ple_layer_ids = [1], strictly inside prelude)
        if (i == 0) {
            try put(a, &tensors, &seed, try L.n(a, i, "ple.ple_embedding.ngram_embedding.weight"), &.{ ple_rows, ple_hd }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "ple.key_proj.weight"), &.{ hc_h, ple_dim }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "ple.value_proj.weight"), &.{ h, ple_dim }, 0.1);
            try tensors.append(a, .{ .name = try L.n(a, i, "ple.norm_key.weight"), .shape = &.{hc_h}, .data = ones_hc });
            try tensors.append(a, .{ .name = try L.n(a, i, "ple.norm_query.weight"), .shape = &.{hc_h}, .data = ones_hc });
            try tensors.append(a, .{ .name = try L.n(a, i, "ple.norm_conv.weight"), .shape = &.{hc_h}, .data = ones_hc });
            try put(a, &tensors, &seed, try L.n(a, i, "ple.conv1d.weight"), &.{ hc_h, 4, 1 }, 0.2);
        }

        if ((i + 1) % 4 != 0) {
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_qkv.weight"), &.{ conv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_z.weight"), &.{ hv * dv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_a.weight"), &.{ hv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.in_proj_b.weight"), &.{ hv, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.conv1d.weight"), &.{ conv, 4, 1 }, 0.2);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.A_log"), &.{hv}, 0.3);
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.dt_bias"), &.{hv}, 0.3);
            try tensors.append(a, .{ .name = try L.n(a, i, "linear_attn.norm.weight"), .shape = &.{dv}, .data = ones_h[0..dv] });
            try put(a, &tensors, &seed, try L.n(a, i, "linear_attn.out_proj.weight"), &.{ h, hv * dv }, 0.1);
        } else {
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.q_proj.weight"), &.{ 2 * heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.k_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.v_proj.weight"), &.{ kv_heads * hd, h }, 0.1);
            try put(a, &tensors, &seed, try L.n(a, i, "self_attn.o_proj.weight"), &.{ h, heads * hd }, 0.1);
            try tensors.append(a, .{ .name = try L.n(a, i, "self_attn.q_norm.weight"), .shape = &.{hd}, .data = ones_h[0..hd] });
            try tensors.append(a, .{ .name = try L.n(a, i, "self_attn.k_norm.weight"), .shape = &.{hd}, .data = ones_h[0..hd] });
        }

        // MoE (4 experts, top-2 + gated shared expert)
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.gate.weight"), &.{ experts, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.switch_mlp.gate_proj.weight"), &.{ experts, inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.switch_mlp.up_proj.weight"), &.{ experts, inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.switch_mlp.down_proj.weight"), &.{ experts, h, inter }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.shared_expert.gate_proj.weight"), &.{ se_inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.shared_expert.up_proj.weight"), &.{ se_inter, h }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.shared_expert.down_proj.weight"), &.{ h, se_inter }, 0.1);
        try put(a, &tensors, &seed, try L.n(a, i, "mlp.shared_expert_gate.weight"), &.{ 1, h }, 0.1);
    }

    // Pre-folded v4 sidecar (`loop_adapter_mlx.safetensors`) for core 1..3, T=2, mixer @ L2, coda LoRA @ L3
    var sidecar: std.ArrayList(fx.Tensor) = .empty;
    try sidecar.append(a, .{ .name = "workspace_entry.norm_s.weight", .shape = &.{ hc, h }, .data = zeros_hc });
    try sidecar.append(a, .{ .name = "workspace_entry.norm_a.weight", .shape = &.{ hc, h }, .data = zeros_hc });
    try put(a, &sidecar, &seed, "workspace_entry.entry_a_t", &.{ 2 * hc_h, rank }, 0.05);
    try put(a, &sidecar, &seed, "workspace_entry.entry_b_t", &.{ rank, hc_h }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.workspace_entry.gs_tanh", &.{ hc, h }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.workspace_entry.gm", &.{ hc, h }, 0.02);

    try sidecar.append(a, .{ .name = "mixer.2.norm.weight", .shape = &.{ hc, h }, .data = zeros_hc });
    try put(a, &sidecar, &seed, "mixer.2.mix_a_t", &.{ hc_h, rank }, 0.05);
    try put(a, &sidecar, &seed, "mixer.2.mix_b_t", &.{ rank, hc_h }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.mixer.2.gamma", &.{ hc, h }, 0.02);
    try sidecar.append(a, .{ .name = "pass.1.mixer.2.one_plus_dkappa", .shape = &.{ hc, h }, .data = ones_hc });

    // Core pass 1 LoRAs on L1 (GDN + MoE router + SharedExpert) and L2
    try put(a, &sidecar, &seed, "pass.1.layers.1.linear_attn.out_proj.a_t", &.{ hv * dv, rank }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.layers.1.linear_attn.out_proj.b_eff_t", &.{ rank, h }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.layers.1.mlp.gate.lora_proj.a_t", &.{ h, 4 }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.layers.1.mlp.gate.lora_proj.b_eff_t", &.{ 4, experts }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.layers.2.mlp.shared_expert.down_proj.a_t", &.{ se_inter, rank }, 0.05);
    try put(a, &sidecar, &seed, "pass.1.layers.2.mlp.shared_expert.down_proj.b_eff_t", &.{ rank, h }, 0.05);
    // Coda L3 (full attention) LoRA
    try put(a, &sidecar, &seed, "coda.layers.3.self_attn.o_proj.a_t", &.{ heads * hd, rank }, 0.05);
    try put(a, &sidecar, &seed, "coda.layers.3.self_attn.o_proj.b_eff_t", &.{ rank, h }, 0.05);

    const specials = [_]kit.sdk.byte_tokenizer.Special{
        .{ .id = 256, .content = "<|end|>" },
        .{ .id = 257, .content = "<|system|>" },
        .{ .id = 258, .content = "<|user|>" },
        .{ .id = 259, .content = "<|assistant|>" },
    };

    return .{ .files = try a.dupe(fx.File, &.{
        .{ .name = "config.json", .bytes =
        \\{"model_type":"looped_qwen4_moe","tie_word_embeddings":false,"eos_token_id":256,
        \\ "text_config":{"model_type":"qwen4_moe_text","hidden_size":64,"num_hidden_layers":4,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":260,"rms_norm_eps":1e-6,
        \\ "full_attention_interval":4,"linear_num_key_heads":1,"linear_num_value_heads":2,"linear_key_head_dim":32,
        \\ "linear_value_head_dim":32,"linear_conv_kernel_dim":4,"max_position_embeddings":4096,
        \\ "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,
        \\ "hc_count":4,"hc_lowrank":32,"ple_layer_ids":[1],"ple_embed_dim":64,"ngram_size":3,"heads_per_ngram":2,
        \\ "ngram_vocab_size_base":16,"make_ngram_vocab_size_divisible_by":8,
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}},
        \\ "looped_qwen":{"core_start":1,"core_end":3,"num_passes":2,"coda_lora_layers":1,
        \\ "mixer_layers":[2],"delta_rms_match":true,"loop_cd_omega":0.15,"loop_cd_ref":"first"}}
        },
        .{ .name = "generation_config.json", .bytes = "{\"temperature\":0.6}" },
        .{ .name = "tokenizer.json", .bytes = try kit.sdk.byte_tokenizer.json(a, &specials) },
        .{ .name = "tokenizer_config.json", .bytes =
        \\{"eos_token":"<|end|>","chat_template":"{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"}
        },
        .{ .name = "model.safetensors", .bytes = try fx.safetensors(a, tensors.items) },
        .{ .name = "loop_adapter_mlx.safetensors", .bytes = try fx.safetensors(a, sidecar.items) },
        .{ .name = "loop_adapter_mlx.json", .bytes =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","delta_rms_match":true,"gates_prefolded_tanh":true,
        \\ "num_passes":2,"core_start":1,"core_end":3,"hc_count":4,"hidden_size":64,"mixer_layers":[2],
        \\ "mixer_source":"layer_tap","s_hat_mode":"rms_match","loop_cd_omega":0.15,"loop_cd_ref":"first",
        \\ "loop_cd_rms_mode":"per_stream"}
        },
    }) };
}

test "thai token detector: matches Thai tokens and rejects ASCII/code tokens" {
    try std.testing.expect(isThaiToken(148305));
    try std.testing.expect(isThaiToken(18064));
    try std.testing.expect(isThaiToken(204892));
    try std.testing.expect(!isThaiToken(0));
    try std.testing.expect(!isThaiToken(97));
    try std.testing.expect(!isThaiToken(10000));
    try std.testing.expect(!hasThaiTokens(&.{ 1, 2, 3, 500, 12345 }));
    try std.testing.expect(hasThaiTokens(&.{ 1, 2, 148372, 500 }));
}

test "dynamic T1<->T2 router: closed think -> T1, open think + hard/long -> T2" {
    const no_think = [_]u32{ 10, 20, TOK_THINK_OPEN, 271, TOK_THINK_CLOSE, 271 };
    const open_short = [_]u32{ 10, 20, 30, TOK_THINK_OPEN, 198 };
    const open_code = [_]u32{ 10, 687, 30, TOK_THINK_OPEN, 198 }; // " def"
    try std.testing.expect(hasClosedThinkTail(&no_think));
    try std.testing.expect(!hasClosedThinkTail(&open_short));
    try std.testing.expect(!decideUseExtraPasses(1, 64, &no_think, 100));
    try std.testing.expect(!decideUseExtraPasses(1, 64, &open_short, 20));
    try std.testing.expect(decideUseExtraPasses(1, 64, &open_short, 80));
    try std.testing.expect(decideUseExtraPasses(1, 64, &open_code, 20));
    try std.testing.expect(!decideUseExtraPasses(2, 64, &no_think, 100));
    try std.testing.expect(decideUseExtraPasses(2, 64, &open_short, 20));
    try std.testing.expect(decideUseExtraPasses(0, 64, &no_think, 10));
}

test {
    _ = config;
    _ = ple;
}
