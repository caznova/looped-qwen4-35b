//! Looped Qwen4-35B-A3B MoE (`qwen4_moe` / `qwen4_exp`) outside plugin claim, config parser, and hybrid GDN+QSA cache layout.
//! MLX-free: `claims` and `parse` run with no GPU device.
//!
//! Claims:
//! - `.by_type` on `"looped_qwen4_moe"` (conformance fixture & explicit packs).
//! - `.by_marker` on `"qwen4_moe"` / `"qwen4_moe_text"` / `"qwen4_exp"` / `"qwen4_exp_text"` ONLY when
//!   `loop_adapter_mlx.safetensors`, `loop_adapter.safetensors`, or `"looped_qwen"` is present,
//!   leaving standard un-looped Qwen4-35B-A3B packs untouched on mlx-serve built-in `qwen4_exp`.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const common = kit.abi.common;

pub const model_types = [_][]const u8{"looped_qwen4_moe"};

pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) common.Claim {
    const mt = model_type.slice();
    if (std.mem.eql(u8, mt, "looped_qwen4_moe")) return .by_type;
    if (std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text") or
        std.mem.eql(u8, mt, "qwen4_exp") or std.mem.eql(u8, mt, "qwen4_exp_text"))
    {
        if (dir.has("loop_adapter_mlx.safetensors") or dir.has("loop_adapter.safetensors") or
            std.mem.indexOf(u8, config_json.slice(), "\"looped_qwen\"") != null)
        {
            return .by_marker;
        }
    }
    return .no;
}

pub const LoopConfig = struct {
    num_passes: u32 = 3,
    core_start: u32 = 12,
    core_end: u32 = 28,
    coda_lora_layers: u32 = 4,
    /// Bitmask of physical layer indices (0..127) that have a `CrossPassMixer`.
    /// Zero means "all core layers have a mixer" (or loaded dynamically from sidecar).
    mixer_mask: u128 = 0,
    delta_rms_match: bool = true,
    s_hat_rms_match: bool = true,
    mixer_layer_tap: bool = true,
    loop_cd_omega: f32 = 0.15,
    /// 1-indexed reference pass (1 = pass 0 / first; num_passes - 1 = penult).
    loop_cd_ref_pass: u32 = 1,
    loop_cd_rms_match: bool = true,
    loop_cd_per_stream: bool = true,
    /// Automatically drop LoopCD omega to 0.0 for prompts containing Thai script tokens.
    auto_thai_omega: bool = true,
    /// Scale for optional merged HF SVD trunk LoRA (`extra_svd_lora.safetensors`); 0 disables.
    extra_lora_scale: f32 = 1.0,
    /// Scale for optional `lm_head` Multilingual-Fix LoRA inside `extra_svd_lora.safetensors`; 0 disables.
    lm_head_lora_scale: f32 = 1.0,
    /// Scale for optional per-layer residual steering / ablation vectors (`steering_vectors.safetensors`).
    steering_scale: f32 = 1.0,
    /// Contraction mode for DFlash2 4-stream -> 1-stream layer taps (0..9; overridden by LOOPED_QWEN4_MOE_DFLASH_TAP_MODE).
    dflash_tap_mode: u8 = 1,
    /// Dynamic T1<->T2 per-slot pass routing (0=static, 1=smart auto, 2=think-tag strict, 3=code/math only).
    dynamic_t_mode: u8 = 0,
    /// Prompt length threshold (tokens) for smart auto T1->T2 promotion in mode 1.
    dynamic_t_min_tokens: u32 = 64,
    /// Dynamic per-slot LoRA routing (0=static, 1=smart T1/T2 auto, 2=Thai-routed trunk, 3=Thai-only full).
    dynamic_lora_mode: u8 = 0,
    /// Scale for optional code-specialist SVD trunk LoRA (`extra_svd_lora_code.safetensors`); 0 disables.
    code_lora_scale: f32 = 1.0,

    pub fn hasMixer(lp: *const LoopConfig, phys_layer: u32) bool {
        if (phys_layer < lp.core_start or phys_layer >= lp.core_end) return false;
        if (lp.mixer_mask == 0) return true;
        return (lp.mixer_mask & (@as(u128, 1) << @intCast(phys_layer))) != 0;
    }
};

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    partial_rotary_factor: f32 = 0.25,
    max_position_embeddings: u32 = 262144,
    tie_word_embeddings: bool = false,
    full_attention_interval: u32 = 4,

    // GatedDeltaNet
    linear_num_key_heads: u32 = 16,
    linear_num_value_heads: u32 = 32,
    linear_key_head_dim: u32 = 128,
    linear_value_head_dim: u32 = 128,
    linear_conv_kernel_dim: u32 = 4,
    sigmoid_gate: bool = true,

    // MoE
    num_experts: u32 = 256,
    num_experts_per_tok: u32 = 8,
    moe_intermediate_size: u32 = 512,
    shared_expert_intermediate_size: u32 = 512,
    norm_topk_prob: bool = true,

    // Hyper-Connections
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,

    // QSA indexer
    indexer_n_heads: u32 = 4,
    indexer_kv_heads: u32 = 1,
    indexer_head_dim: u32 = 128,
    indexer_budget: u32 = 2048,
    indexer_compress_ratio: u32 = 4,

    // PLE / N-gram embedding (1-indexed layer IDs per HF config; e.g. [2] -> phys layer 1)
    ple_layer_phys: i32 = -1,
    ple_embed_dim: u32 = 2048,
    ple_conv_kernel_size: u32 = 4,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_size_base: u64 = 10_000_000,
    make_ngram_vocab_size_divisible_by: u64 = 512,
    split_ngram_parts: u32 = 128,
    seed: u64 = 1234,
    ngram_eos_id: u32 = 248044,

    quant: abi.Quant = .{},
    loop: LoopConfig = .{},
    has_mtp: bool = false,
    cache_ns: []const u8 = "",

    pub fn hcHidden(c: *const Config) u32 {
        return c.hc_count * c.hidden_size;
    }

    pub fn linear(c: *const Config, i: u32) bool {
        return (i + 1) % c.full_attention_interval != 0;
    }

    pub fn physLayer(c: *const Config, slot: u32) u32 {
        const lp = c.loop;
        if (slot < lp.core_start) return slot;
        const core_len = lp.core_end - lp.core_start;
        const core_span = lp.num_passes * core_len;
        if (slot < lp.core_start + core_span) {
            return lp.core_start + (slot - lp.core_start) % core_len;
        }
        return lp.core_end + (slot - lp.core_start - core_span);
    }

    pub fn linearSlot(c: *const Config, slot: u32) bool {
        return c.linear(c.physLayer(slot));
    }

    pub fn cacheLayers(c: *const Config) u32 {
        const lp = c.loop;
        const core_len = lp.core_end - lp.core_start;
        return lp.core_start + lp.num_passes * core_len + (c.num_hidden_layers - lp.core_end);
    }

    pub fn ropeDims(c: *const Config) u32 {
        return @intFromFloat(@round(@as(f32, @floatFromInt(c.head_dim)) * c.partial_rotary_factor));
    }

    pub fn formatLayoutNamespace(c: *const Config, a: std.mem.Allocator) ![]const u8 {
        const lp = c.loop;
        if (lp.loop_cd_omega != 0.0 and lp.num_passes >= 2) {
            return std.fmt.allocPrint(a, "looped-qwen4-moe-t{d}-cd-r{d}-w{d:.4}-at{d}", .{
                lp.num_passes,
                lp.loop_cd_ref_pass,
                lp.loop_cd_omega,
                @intFromBool(lp.auto_thai_omega),
            });
        }
        return std.fmt.allocPrint(a, "looped-qwen4-moe-t{d}", .{lp.num_passes});
    }
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "looped_qwen4_moe: " ++ why);
}

fn failed(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.failed, "looped_qwen4_moe: " ++ why);
}

fn field(o: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = o.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn int(v: ?std.json.Value) ?u32 {
    const val = v orelse return null;
    if (val != .integer or val.integer < 0 or val.integer > std.math.maxInt(u32)) return null;
    return @intCast(val.integer);
}

fn int64(v: ?std.json.Value) ?u64 {
    const val = v orelse return null;
    if (val != .integer or val.integer < 0) return null;
    return @intCast(val.integer);
}

fn float(v: ?std.json.Value) ?f32 {
    const val = v orelse return null;
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn boolean(v: ?std.json.Value) ?bool {
    const val = v orelse return null;
    return if (val == .bool) val.bool else null;
}

fn str(v: ?std.json.Value) ?[]const u8 {
    const val = v orelse return null;
    return if (val == .string) val.string else null;
}

fn quantizationOf(root: std.json.ObjectMap) ?abi.Quant {
    const qv = field(root, "quantization") orelse field(root, "quantization_config") orelse return .{};
    if (qv != .object) return null;
    const qo = qv.object;
    const bits = int(field(qo, "bits")) orelse return .{};
    const gs = int(field(qo, "group_size")) orelse 64;
    const mode_s = str(field(qo, "mode")) orelse "affine";
    const mode: abi.QuantMode = if (std.mem.eql(u8, mode_s, "affine"))
        .affine
    else if (std.mem.eql(u8, mode_s, "nvfp4"))
        .nvfp4
    else if (std.mem.eql(u8, mode_s, "mxfp4"))
        .mxfp4
    else if (std.mem.eql(u8, mode_s, "mxfp8"))
        .mxfp8
    else
        return null;
    if (mode == .affine and (bits < 2 or bits > 8 or gs == 0 or gs % 32 != 0)) return null;
    return .{ .bits = @intCast(bits), .group_size = gs, .mode = mode };
}

fn readEnvPasses() ?u32 {
    inline for (.{ "LOOPED_QWEN4_MOE_NUM_PASSES", "LOOPED_QWEN_NUM_PASSES" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (s.len > 0) {
                if (std.fmt.parseInt(u32, s, 10) catch null) |v| {
                    if (v >= 1 and v <= 8) return v;
                }
            }
        }
    }
    return null;
}

fn readEnvCdOmega() ?f32 {
    inline for (.{ "LOOPED_QWEN4_MOE_CD_OMEGA", "LOOPED_QWEN_CD_OMEGA" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (s.len > 0) {
                if (std.fmt.parseFloat(f32, s) catch null) |v| {
                    if (std.math.isFinite(v) and v >= 0.0) return v;
                }
            }
        }
    }
    return null;
}

fn readEnvCdRefFirst() ?bool {
    inline for (.{ "LOOPED_QWEN4_MOE_CD_REF", "LOOPED_QWEN_CD_REF" }) |name| {
        if (std.c.getenv(name)) |raw| {
            const s = std.mem.span(raw);
            if (std.mem.eql(u8, s, "first") or std.mem.eql(u8, s, "0")) return true;
            if (std.mem.eql(u8, s, "prev") or std.mem.eql(u8, s, "penult")) return false;
        }
    }
    return null;
}

fn readEnvU32(comptime name: [:0]const u8) ?u32 {
    if (std.c.getenv(name)) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0) return std.fmt.parseInt(u32, s, 10) catch null;
    }
    return null;
}

fn readEnvU8(comptime name: [:0]const u8) ?u8 {
    if (std.c.getenv(name)) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0) return std.fmt.parseInt(u8, s, 10) catch null;
    }
    return null;
}

fn readEnvF32(comptime name: [:0]const u8) ?f32 {
    if (std.c.getenv(name)) |raw| {
        const s = std.mem.span(raw);
        const v = std.fmt.parseFloat(f32, s) catch return null;
        if (std.math.isFinite(v)) return v;
    }
    return null;
}

fn readEnvAutoThai() ?bool {
    if (std.c.getenv("LOOPED_QWEN4_MOE_AUTO_THAI_OMEGA")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off")) return false;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on")) return true;
    }
    return null;
}

fn parseLoop(root: std.json.ObjectMap, cfg: std.json.ObjectMap, n_layers: u32) ?LoopConfig {
    var lp: LoopConfig = .{
        .num_passes = 3,
        .core_start = if (n_layers == 40) 12 else n_layers / 4,
        .core_end = if (n_layers == 40) 28 else (3 * n_layers) / 4,
        .coda_lora_layers = if (n_layers == 40) 4 else 1,
        .mixer_mask = 0,
        .delta_rms_match = true,
        .s_hat_rms_match = true,
        .mixer_layer_tap = true,
        .loop_cd_omega = 0.15,
        .loop_cd_ref_pass = 1,
        .loop_cd_rms_match = true,
        .loop_cd_per_stream = true,
        .auto_thai_omega = true,
    };
    var ref_first: bool = true;
    var explicit_omega: bool = false;

    const lobj_val = field(root, "looped_qwen") orelse field(cfg, "looped_qwen");
    if (lobj_val) |lv| {
        if (lv != .object) return null;
        const lo = lv.object;
        if (field(lo, "num_passes")) |v| lp.num_passes = int(v) orelse return null;
        if (field(lo, "core_start")) |v| lp.core_start = int(v) orelse return null;
        if (field(lo, "core_end")) |v| lp.core_end = int(v) orelse return null;
        if (field(lo, "coda_lora_layers")) |v| lp.coda_lora_layers = int(v) orelse return null;
        if (field(lo, "delta_rms_match")) |v| lp.delta_rms_match = boolean(v) orelse return null;
        if (field(lo, "loop_cd_rms_match")) |v| lp.loop_cd_rms_match = boolean(v) orelse return null;
        if (field(lo, "auto_thai_omega")) |v| lp.auto_thai_omega = boolean(v) orelse return null;
        if (str(field(lo, "s_hat_mode"))) |s| lp.s_hat_rms_match = std.mem.eql(u8, s, "rms_match");
        if (str(field(lo, "mixer_source"))) |s| lp.mixer_layer_tap = std.mem.eql(u8, s, "layer_tap");
        if (str(field(lo, "loop_cd_rms_mode"))) |s| lp.loop_cd_per_stream = std.mem.eql(u8, s, "per_stream");
        if (field(lo, "loop_cd_omega")) |v| {
            lp.loop_cd_omega = float(v) orelse return null;
            explicit_omega = true;
        }
        if (str(field(lo, "loop_cd_ref"))) |s| {
            if (std.mem.eql(u8, s, "first")) {
                ref_first = true;
            } else if (std.mem.eql(u8, s, "prev")) {
                ref_first = false;
            } else return null;
        }
        if (field(lo, "mixer_layers")) |mv| {
            if (mv != .array) return null;
            var mask: u128 = 0;
            for (mv.array.items) |it| {
                const lid = int(it) orelse return null;
                if (lid >= 128) return null;
                mask |= @as(u128, 1) << @intCast(lid);
            }
            lp.mixer_mask = mask;
        }
    }

    if (readEnvPasses()) |ep| lp.num_passes = ep;
    if (readEnvCdOmega()) |ew| {
        lp.loop_cd_omega = ew;
        explicit_omega = true;
    }
    if (readEnvCdRefFirst()) |ef| ref_first = ef;
    if (readEnvAutoThai()) |at| lp.auto_thai_omega = at;
    if (readEnvF32("LOOPED_QWEN4_MOE_EXTRA_LORA_SCALE")) |v| lp.extra_lora_scale = v;
    if (readEnvF32("LOOPED_QWEN4_MOE_LM_HEAD_LORA_SCALE")) |v| lp.lm_head_lora_scale = v;
    if (readEnvF32("LOOPED_QWEN4_MOE_STEERING_SCALE")) |v| lp.steering_scale = v;
    if (readEnvU8("LOOPED_QWEN4_MOE_DFLASH_TAP_MODE")) |v| lp.dflash_tap_mode = v;
    if (readEnvU8("LOOPED_QWEN4_MOE_DYNAMIC_T")) |v| lp.dynamic_t_mode = v;
    if (readEnvU32("LOOPED_QWEN4_MOE_DYNAMIC_T_MIN_TOKENS")) |v| lp.dynamic_t_min_tokens = v;
    if (readEnvU8("LOOPED_QWEN4_MOE_DYNAMIC_LORA")) |v| lp.dynamic_lora_mode = v;
    if (readEnvF32("LOOPED_QWEN4_MOE_CODE_LORA_SCALE")) |v| lp.code_lora_scale = v;

    if (lp.num_passes < 1 or lp.num_passes > 8) return null;
    if (lp.core_end <= lp.core_start or lp.core_end > n_layers) return null;
    if (lp.coda_lora_layers > n_layers - lp.core_end) lp.coda_lora_layers = n_layers - lp.core_end;
    if (!explicit_omega and lp.num_passes < 2) lp.loop_cd_omega = 0.0;
    if (lp.num_passes <= 1) {
        lp.loop_cd_omega = 0.0;
        lp.loop_cd_ref_pass = 1;
    } else {
        lp.loop_cd_ref_pass = if (ref_first) 1 else lp.num_passes - 1;
    }
    return lp;
}

const LoopCdErr = error{ UnsupportedMode, NeedsTwoPasses, RefPassOutOfRange, InvalidLoopCd };

fn applySettingsLoopCd(a: std.mem.Allocator, settings_json: []const u8, lp: *LoopConfig) LoopCdErr!void {
    if (settings_json.len == 0) return;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, settings_json, .{}) catch return;
    if (doc != .object) return;
    const lv = field(doc.object, "loopcd") orelse return;
    if (lv != .object) return error.InvalidLoopCd;
    const lo = lv.object;
    if (str(field(lo, "mode"))) |mode| {
        if (std.mem.eql(u8, mode, "off")) {
            lp.loop_cd_omega = 0.0;
            return;
        }
        if (std.mem.eql(u8, mode, "hidden")) {
            if (lp.num_passes < 2) return error.NeedsTwoPasses;
        } else {
            return error.UnsupportedMode;
        }
    }
    if (field(lo, "omega")) |v| {
        const w = float(v) orelse return error.InvalidLoopCd;
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidLoopCd;
        lp.loop_cd_omega = w;
    }
    if (field(lo, "ref_pass")) |v| {
        const rp = int(v) orelse return error.InvalidLoopCd;
        if (rp < 1 or rp >= lp.num_passes) return error.RefPassOutOfRange;
        lp.loop_cd_ref_pass = rp;
    }
    if (field(lo, "rms_match")) |v| {
        lp.loop_cd_rms_match = boolean(v) orelse return error.InvalidLoopCd;
    }
}

fn checkpointBytes(c: *const Config) u64 {
    var lin_slots: u64 = 0;
    const total = c.cacheLayers();
    for (0..total) |s| {
        if (c.linearSlot(@intCast(s))) lin_slots += 1;
    }
    const key_dim: u64 = @as(u64, c.linear_num_key_heads) * c.linear_key_head_dim;
    const val_dim: u64 = @as(u64, c.linear_num_value_heads) * c.linear_value_head_dim;
    const conv_dim = 2 * key_dim + val_dim;
    const conv_b = conv_dim * @as(u64, c.linear_conv_kernel_dim -| 1) * 2;
    const ssm_b = @as(u64, c.linear_num_value_heads) * c.linear_key_head_dim * c.linear_value_head_dim * 2;
    return lin_slots * (conv_b + ssm_b);
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    if (span != null) return unsupported("distributed layer spans not supported");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json.slice(), .{}) catch return failed("invalid config.json");
    if (doc != .object) return failed("config.json not object");
    const root = doc.object;
    const mt = str(field(root, "model_type")) orelse return unsupported("missing model_type");
    const is_own = std.mem.eql(u8, mt, "looped_qwen4_moe");
    const is_q4 = std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text") or
        std.mem.eql(u8, mt, "qwen4_exp") or std.mem.eql(u8, mt, "qwen4_exp_text");
    if (!is_own and !is_q4) return unsupported("unsupported model_type");
    if (!is_own and !dir.has("loop_adapter_mlx.safetensors") and !dir.has("loop_adapter.safetensors") and
        field(root, "looped_qwen") == null)
    {
        return unsupported("not a looped_qwen4_moe pack");
    }

    const cfg: std.json.ObjectMap = if (field(root, "text_config")) |tc|
        (if (tc == .object) tc.object else return failed("text_config not object"))
    else
        root;

    var c: Config = .{
        .vocab_size = int(field(cfg, "vocab_size")) orelse return failed("vocab_size"),
        .hidden_size = int(field(cfg, "hidden_size")) orelse return failed("hidden_size"),
        .num_hidden_layers = int(field(cfg, "num_hidden_layers")) orelse return failed("num_hidden_layers"),
        .num_attention_heads = int(field(cfg, "num_attention_heads")) orelse return failed("num_attention_heads"),
        .num_key_value_heads = int(field(cfg, "num_key_value_heads")) orelse return failed("num_key_value_heads"),
        .head_dim = int(field(cfg, "head_dim")) orelse 256,
        .rms_norm_eps = float(field(cfg, "rms_norm_eps")) orelse 1e-6,
        .rope_theta = float(field(cfg, "rope_theta")) orelse 10_000_000.0,
        .partial_rotary_factor = float(field(cfg, "partial_rotary_factor")) orelse 0.25,
        .max_position_embeddings = int(field(cfg, "max_position_embeddings")) orelse int(field(root, "max_position_embeddings")) orelse 262144,
        .full_attention_interval = int(field(cfg, "full_attention_interval")) orelse 4,
        .linear_num_key_heads = int(field(cfg, "linear_num_key_heads")) orelse 16,
        .linear_num_value_heads = int(field(cfg, "linear_num_value_heads")) orelse 32,
        .linear_key_head_dim = int(field(cfg, "linear_key_head_dim")) orelse 128,
        .linear_value_head_dim = int(field(cfg, "linear_value_head_dim")) orelse 128,
        .linear_conv_kernel_dim = int(field(cfg, "linear_conv_kernel_dim")) orelse 4,
        .num_experts = int(field(cfg, "num_experts")) orelse return unsupported("missing num_experts"),
        .num_experts_per_tok = int(field(cfg, "num_experts_per_tok")) orelse 8,
        .moe_intermediate_size = int(field(cfg, "moe_intermediate_size")) orelse 512,
        .shared_expert_intermediate_size = int(field(cfg, "shared_expert_intermediate_size")) orelse 512,
        .hc_count = int(field(cfg, "hc_count")) orelse 4,
        .hc_lowrank = int(field(cfg, "hc_lowrank")) orelse 256,
        .indexer_n_heads = int(field(cfg, "indexer_n_heads")) orelse 4,
        .indexer_kv_heads = int(field(cfg, "indexer_kv_heads")) orelse 1,
        .indexer_head_dim = int(field(cfg, "indexer_head_dim")) orelse 128,
        .indexer_budget = int(field(cfg, "indexer_budget")) orelse 2048,
        .indexer_compress_ratio = int(field(cfg, "indexer_compress_ratio")) orelse 4,
        .ple_embed_dim = int(field(cfg, "ple_embed_dim")) orelse (int(field(cfg, "hidden_size")) orelse 2048),
        .ple_conv_kernel_size = int(field(cfg, "ple_conv_kernel_size")) orelse 4,
        .ngram_size = int(field(cfg, "ngram_size")) orelse 3,
        .heads_per_ngram = int(field(cfg, "heads_per_ngram")) orelse 8,
        .ngram_vocab_size_base = int64(field(cfg, "ngram_vocab_size_base")) orelse 10_000_000,
        .make_ngram_vocab_size_divisible_by = int64(field(cfg, "make_ngram_vocab_size_divisible_by")) orelse 512,
        .split_ngram_parts = int(field(cfg, "split_ngram_parts")) orelse 128,
        .seed = int64(field(cfg, "seed")) orelse 1234,
    };
    if (boolean(field(root, "tie_word_embeddings"))) |t| c.tie_word_embeddings = t;
    if (boolean(field(cfg, "tie_word_embeddings"))) |t| c.tie_word_embeddings = t;
    if (boolean(field(cfg, "norm_topk_prob"))) |t| c.norm_topk_prob = t;
    if (str(field(cfg, "output_gate_type"))) |gt| c.sigmoid_gate = std.mem.eql(u8, gt, "sigmoid");
    if (field(cfg, "rope_parameters")) |rp| if (rp == .object) {
        if (float(field(rp.object, "partial_rotary_factor"))) |f| c.partial_rotary_factor = f;
        if (float(field(rp.object, "rope_theta"))) |f| c.rope_theta = f;
    };
    if (field(cfg, "ple_layer_ids")) |pv| if (pv == .array and pv.array.items.len > 0) {
        const pid = int(pv.array.items[0]) orelse return failed("ple_layer_ids");
        if (pid == 0 or pid > c.num_hidden_layers) return failed("ple_layer_ids out of range");
        c.ple_layer_phys = @intCast(pid - 1);
    };
    if (field(cfg, "eos_token_id")) |ev| switch (ev) {
        .integer => if (int(ev)) |id| {
            c.ngram_eos_id = id;
        },
        .array => |arr| if (arr.items.len > 0) {
            if (int(arr.items[0])) |id| c.ngram_eos_id = id;
        },
        else => {},
    };

    if (c.num_hidden_layers == 0 or c.num_hidden_layers > 96) return failed("num_hidden_layers");
    if (c.full_attention_interval == 0 or c.hc_count == 0 or c.hc_count > 8) return failed("hc_count");
    if (c.num_experts == 0 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > c.num_experts) return failed("num_experts");
    if (c.ropeDims() == 0 or c.ropeDims() % 2 != 0 or c.ropeDims() > c.head_dim) return failed("partial_rotary_factor");

    c.quant = quantizationOf(root) orelse return unsupported("quantization");
    c.loop = parseLoop(root, cfg, c.num_hidden_layers) orelse return failed("invalid looped_qwen block");
    if (c.ple_layer_phys >= 0 and @as(u32, @intCast(c.ple_layer_phys)) >= c.loop.core_start) {
        return failed("PLE layer must reside strictly inside prelude (< core_start)");
    }
    applySettingsLoopCd(arena.allocator(), settings_json.slice(), &c.loop) catch |err| return switch (err) {
        error.UnsupportedMode => unsupported("loopcd supports off or hidden"),
        error.NeedsTwoPasses => unsupported("loopcd needs at least 2 passes"),
        error.RefPassOutOfRange => unsupported("loopcd ref_pass out of range"),
        error.InvalidLoopCd => failed("invalid loopcd setting"),
    };
    if (c.cacheLayers() > 128) return failed("expanded cache layers exceed 128");
    c.has_mtp = dir.has("mtp-drafter/model.safetensors") or dir.has("model-mtp.safetensors");

    const total_slots = c.cacheLayers();
    var p: abi.Parsed = .{
        .caps = .{
            .batches_decode = true,
            .exact_resumed = true,
            .dflash_capture = true,
        },
    };
    p.cache.ssm_state = .{
        .entries = total_slots,
        .dtype = .bf16,
        .checkpoint_bytes = checkpointBytes(&c),
    };

    const s = &p.shell;
    s.* = .{
        .vocab_size = c.vocab_size,
        .hidden_size = c.hidden_size,
        .intermediate_size = c.moe_intermediate_size,
        .num_hidden_layers = total_slots,
        .num_attention_heads = c.num_attention_heads,
        .num_key_value_heads = c.num_key_value_heads,
        .head_dim = c.head_dim,
        .max_position_embeddings = c.max_position_embeddings,
        .context_cap = c.max_position_embeddings,
        .act_dtype = .bf16,
        .state_dtype = .bf16,
        .quant = c.quant,
        .model_type = abi.Str.of(model_types[0]),
    };
    if (int(field(cfg, "bos_token_id"))) |b| s.bos = b;
    if (field(root, "eos_token_id") orelse field(cfg, "eos_token_id")) |v| switch (v) {
        .integer => if (int(v)) |id| kit.generation.addEos(s, id),
        .array => |arr| for (arr.items) |item| {
            if (int(item)) |id| kit.generation.addEos(s, id);
        },
        else => {},
    };
    p.chat.tool_dialect = .qwen_xml;
    p.chat.sampling_defaults = .{ .top_k = 20, .top_p = 0.95 };
    if (!stub) kit.generation.apply(dir, s);
    p.chat.thinking_default = .on;
    p.chat.reasoning_dialect = .think_tags;
    p.chat.effort_vocab = .qwen38;

    const cfg_out = gpa.create(Config) catch return failed("out of memory");
    cfg_out.* = c;
    cfg_out.cache_ns = cfg_out.formatLayoutNamespace(gpa) catch {
        gpa.destroy(cfg_out);
        return failed("out of memory");
    };
    p.cache.layout_namespace = abi.Str.of(cfg_out.cache_ns);
    p.private = cfg_out;
    out.* = p;
    return .ok;
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.cacheLayers(), cap);
    for (out[0..n], 0..) |*l, i| l.* = if (c.linearSlot(@intCast(i)))
        .{ .kind = .linear }
    else
        .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim };
    return n;
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        if (c.cache_ns.len > 0) gpa.free(c.cache_ns);
        gpa.destroy(c);
    }
    p.private = null;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

// ── MLX-free unit tests ──

const testing = std.testing;

test "looped_qwen4_moe claims: narrow marker rule leaves plain qwen4_moe untouched" {
    const fx = kit.sdk.fixture;
    const f_plain = [_]fx.File{.{ .name = "config.json", .bytes = "{\"model_type\":\"qwen4_moe\"}" }};
    const f_sidecar = [_]fx.File{
        .{ .name = "config.json", .bytes = "{\"model_type\":\"qwen4_moe\"}" },
        .{ .name = "loop_adapter_mlx.safetensors", .bytes = "" },
    };
    const plain = (fx.MemDir{ .files = &f_plain }).packDir();
    const sidecar = (fx.MemDir{ .files = &f_sidecar }).packDir();
    try testing.expectEqual(common.Claim.no, claims(abi.Str.of("qwen4_moe"), abi.Str.of("{\"model_type\":\"qwen4_moe\"}"), &plain));
    try testing.expectEqual(common.Claim.by_marker, claims(abi.Str.of("qwen4_moe"), abi.Str.of("{\"model_type\":\"qwen4_moe\"}"), &sidecar));
    try testing.expectEqual(common.Claim.by_type, claims(abi.Str.of("looped_qwen4_moe"), abi.Str.of("{\"model_type\":\"looped_qwen4_moe\"}"), &plain));
}

test "looped_qwen4_moe parse: expands 40-layer Qwen4-35B-A3B 5-bit T=3 to 72 slots with sparse mixers" {
    const cfg_str =
        \\{"model_type":"qwen4_moe","quantization":{"bits":5,"group_size":64,"mode":"affine"},
        \\ "text_config":{"vocab_size":248320,"hidden_size":2048,"num_hidden_layers":40,
        \\ "num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,
        \\ "linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
        \\ "num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
        \\ "hc_count":4,"hc_lowrank":256,"ple_layer_ids":[2],"eos_token_id":248044,
        \\ "rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000}},
        \\ "looped_qwen":{"core_start":12,"core_end":28,"num_passes":3,"coda_lora_layers":4,
        \\ "mixer_layers":[15,19,23,27],"loop_cd_omega":0.15,"loop_cd_ref":"first"}}
    ;
    const fx = kit.sdk.fixture;
    const files = [_]fx.File{
        .{ .name = "config.json", .bytes = cfg_str },
        .{ .name = "loop_adapter_mlx.safetensors", .bytes = "" },
    };
    const dir = (fx.MemDir{ .files = &files }).packDir();
    var parsed: abi.Parsed = .{};
    const v = parse(&dir, abi.Str.of(cfg_str), abi.Str.of(""), null, true, &parsed);
    try testing.expect(v.isOk());
    defer freeParsed(&parsed);
    const c = of(&parsed);
    try testing.expectEqual(@as(u32, 72), c.cacheLayers());
    try testing.expectEqual(@as(u32, 72), parsed.shell.num_hidden_layers);
    try testing.expectEqual(@as(i32, 1), c.ple_layer_phys);
    try testing.expectEqual(@as(u32, 12), c.physLayer(12));
    try testing.expectEqual(@as(u32, 12), c.physLayer(28));
    try testing.expectEqual(@as(u32, 12), c.physLayer(44));
    try testing.expectEqual(@as(u32, 28), c.physLayer(60));
    try testing.expect(!c.loop.hasMixer(12));
    try testing.expect(c.loop.hasMixer(15));
    try testing.expect(c.loop.hasMixer(19));
    try testing.expect(c.loop.hasMixer(23));
    try testing.expect(c.loop.hasMixer(27));
    try testing.expectEqual(@as(u32, 5), parsed.shell.quant.bits);
}
