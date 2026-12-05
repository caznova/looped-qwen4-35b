//! Builds `liblooped_qwen4_moe.dylib` against the pinned `mlx-serve` plugin kit.
pub fn build(b: *@import("std").Build) void {
    _ = @import("mlx_serve_kit").plugin(b, .{ .name = "looped_qwen4_moe" });
}
