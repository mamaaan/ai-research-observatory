# Skill: CLI scaffold

When asked to build a Click-based CLI:

- Use `@click.command()` for single command, `@click.group()` for multi-command.
- Always add `--help`. Click does this automatically with docstring.
- Each option needs a short docstring inside the decorator.
- Return non-zero exit codes via `sys.exit(1)` (or `raise click.ClickException(...)`) on error paths.
- Print user-facing output to stdout, errors to stderr.
- Keep the entrypoint at the bottom: `if __name__ == "__main__": cli()`.
- Always validate inputs before doing IO (URL well-formed, path writable).
