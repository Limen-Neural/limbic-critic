#!/usr/bin/env bash
set -euo pipefail

if messages=$(cargo check --locked --lib --no-default-features --message-format=json); then
    echo "Expected the build without a tanh provider to fail" >&2
    exit 1
fi

# Count top-level rustc errors only, excluding notes and Cargo's build summary.
jq -se '
    map(select(.reason == "compiler-message" and .message.level == "error") | .message)
    | if length == 1 and .[0].code == null and
         (.[0].message | contains("`tanh` provider") and
                         contains("keep the default `std` feature") and
                         contains("enable `libm`"))
      then .[0].message
      else error("Expected only the provider diagnostic, got: \(map({code: .code.code, message}))")
      end
' <<< "$messages"
