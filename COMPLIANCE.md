# API Compliance Declaration

This framework is a frontend routing wrapper over the `ml-switcheroo-compiler` (`v0.0.5`) backend engine and `ml-switcheroo-ir` (`v0.0.10`) Intermediate Representation, verified in test/CI against `ml-ecosystem-snapshots` (`v0.0.9`, `mlx_v0.32.5`).
All mathematical and gradient computations evaluate through the central abstract IR and Haskell-inspired algebraic dialect contracts (`FrontendDialectContract`, `CheckedIso`, `Codec`, `Result`, and `Validation`).

- **100% Target API Parity**: Maintained and verified against `ml-ecosystem-snapshots` (`v0.0.9`, `mlx_v0.32.5`).
- **100% Documentation Coverage**: Maintained across modules, classes, functions, and arguments.
- **100% Test Coverage**: Maintained (function, line, and branch), evaluating the compiler backend and algebraic dialect laws.
- **Strong Typing**: Maintained with GHC Core-style typeclass witness dictionaries, closed algebraic sum types, and zero `Any`/`object`/`cast`/reflection/dunder hacks.
- **Minimal Runtime Dependencies**: Runtime purely depends on `ml-switcheroo-compiler`, `ml-switcheroo-ir`, `pydantic`, and standard library types (`ml-ecosystem-snapshots` is scoped strictly to `[test]` verification; `ml-switcheroo` is omitted as unused).
