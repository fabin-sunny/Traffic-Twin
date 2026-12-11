# Browser simulation package

These wasm-bindgen files are a snapshot of the working policy-enabled browser runtime previously available locally in `sim-core/pkg`. The snapshot includes the generated JavaScript, TypeScript declarations, and WebAssembly binary. Vite loads it directly so Cloudflare Pages can build the viewer with Node.js.

The current Rust checkout exports a smaller API. To update this snapshot, build a policy-enabled source revision with `wasm-pack build --target web` from its `sim-core` directory. Check that the generated `World` exposes `set_policy` and `set_controller_mode`, then replace the four generated files together. Run the web build and verify that the AI and fixed-timer worlds both start.
