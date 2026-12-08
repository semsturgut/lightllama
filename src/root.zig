const builtin = @import("builtin");

pub const gguf = @import("gguf.zig");
pub const quant = @import("quant.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const sampler = @import("sampler.zig");
pub const qwen4 = @import("qwen4.zig");
pub const expert_cache = @import("expert_cache.zig");
pub const agent = @import("agent.zig");
pub const server = @import("server.zig");
pub const metal = if (builtin.os.tag == .macos) @import("metal.zig") else void;
pub const vision = if (builtin.os.tag == .macos) @import("vision.zig") else void;

test {
    _ = gguf;
    _ = quant;
    _ = tokenizer;
    _ = sampler;
    _ = qwen4;
    _ = expert_cache;
    _ = agent;
    _ = server;
    if (builtin.os.tag == .macos) {
        _ = metal;
        _ = vision;
    }
}
