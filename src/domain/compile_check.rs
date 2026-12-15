//! Temporary rustc-only wrapper used to type-check and run domain tests while
//! concurrent cargo processes hold the shared target lock.

#[path = "mod.rs"]
pub mod domain;
