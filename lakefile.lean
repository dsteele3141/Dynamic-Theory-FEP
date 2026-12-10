import Lake
open Lake DSL

package «Dynamic_Theory_FEP» where

-- The companion paper's code, pinned to a tagged release; it brings Mathlib (v4.34.1).
require «Dynamic_Theory» from git "https://github.com/dsteele3141/Dynamic-Theory-GR-SM" @ "v1.1-cpc"

@[default_target]
lean_lib FEP where
  srcDir := "code/lean"
  globs := #[
    .one `CompositeCaratheodory,
    .one `GibbsVariational,
    .one `GibbsVariationalContinuous,
    .one `QuantumGibbs
  ]
