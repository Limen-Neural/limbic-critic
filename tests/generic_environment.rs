// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 Limen-Neural contributors

#[path = "../examples/generic_environment.rs"]
mod generic_environment;

#[test]
fn generic_environment_example_is_self_checking() {
    generic_environment::main();
}
