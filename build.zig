const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    // Default to ReleaseFast so `zig build` and `zig build setup` always produce a full-speed binary!
    const optimize: std.builtin.Optimize = b.option(
        std.builtin.Optimize,
        "optimize",
        "Prioritize performance, safety, or binary size (default: fast)",
    ) orelse .fast;
    const model_choice = b.option(
        []const u8,
        "model",
        "Model preset for `zig build setup`: auto (default), iq2, iq4, or all",
    ) orelse "auto";
    const dry_run = b.option(
        bool,
        "dry-run",
        "Print model download plan in `zig build setup` without downloading",
    ) orelse false;

    const mod = b.addModule("airmind", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    if (target.result.os.tag == .macos) {
        mod.addIncludePath(b.path("src"));
        mod.addCSourceFile(.{
            .file = b.path("src/metal_bridge.m"),
            .flags = &.{ "-fobjc-arc", "-O3", "-Wall" },
        });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
        mod.linkFramework("AppKit", .{});
        mod.linkFramework("ImageIO", .{});
        mod.linkFramework("CoreGraphics", .{});
        mod.link_libc = true;
    }

    const exe = b.addExecutable(.{
        .name = "airmind",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "airmind", .module = mod },
            },
        }),
    });

    if (target.result.os.tag == .macos) {
        exe.root_module.linkFramework("Metal", .{});
        exe.root_module.linkFramework("Foundation", .{});
        exe.root_module.linkFramework("AppKit", .{});
        exe.root_module.linkFramework("ImageIO", .{});
        exe.root_module.linkFramework("CoreGraphics", .{});
        exe.root_module.link_libc = true;
    }

    b.installArtifact(exe);

    // One-command setup: builds ReleaseFast binary AND downloads the optimal model shards for this machine!
    // Usage: `zig build setup` (or `zig build setup -Dmodel=iq4`)
    const setup_step = b.step("setup", "Build AirMind (ReleaseFast) and download required model weights");
    const dl_cmd = b.addSystemCommand(&.{ "bash", "scripts/download_models.sh", model_choice });
    if (dry_run) {
        dl_cmd.setEnvironmentVariable("AIRMIND_DRY_RUN", "1");
    }
    dl_cmd.step.dependOn(b.getInstallStep());
    setup_step.dependOn(&dl_cmd.step);

    const run_step = b.step("run", "Build and launch AirMind");
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();

    // Unit tests always run with safety checks enabled (.debug)
    const test_mod = b.addModule("airmind_test", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .debug,
    });
    if (target.result.os.tag == .macos) {
        test_mod.addIncludePath(b.path("src"));
        test_mod.addCSourceFile(.{
            .file = b.path("src/metal_bridge.m"),
            .flags = &.{ "-fobjc-arc", "-O3", "-Wall" },
        });
        test_mod.linkFramework("Metal", .{});
        test_mod.linkFramework("Foundation", .{});
        test_mod.linkFramework("AppKit", .{});
        test_mod.linkFramework("ImageIO", .{});
        test_mod.linkFramework("CoreGraphics", .{});
        test_mod.link_libc = true;
    }

    const mod_tests = b.addTest(.{
        .root_module = test_mod,
    });
    const run_mod_tests = b.addRunArtifact(mod_tests);

    const exe_test_root = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "airmind", .module = test_mod },
        },
    });
    if (target.result.os.tag == .macos) {
        exe_test_root.linkFramework("Metal", .{});
        exe_test_root.linkFramework("Foundation", .{});
        exe_test_root.linkFramework("AppKit", .{});
        exe_test_root.linkFramework("ImageIO", .{});
        exe_test_root.linkFramework("CoreGraphics", .{});
        exe_test_root.link_libc = true;
    }
    const exe_tests = b.addTest(.{
        .root_module = exe_test_root,
    });
    const run_exe_tests = b.addRunArtifact(exe_tests);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
}
