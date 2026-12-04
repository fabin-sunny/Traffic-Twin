// Rust library entry point exposing simulation modules, World WASM wrapper, and greet().
use wasm_bindgen::prelude::*;

pub mod car;
pub mod rng;
pub mod sim;
pub mod world;

pub use world::World;

// Returns a greeting string to verify the wasm-bindgen bridge from the browser frontend.
#[wasm_bindgen]
pub fn greet() -> String {
    "Hello from sim-core WebAssembly!".to_string()
}
