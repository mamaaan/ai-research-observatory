# Skill: Tests before code

When asked to write a function:

- Write a one-line assertion FIRST that proves correctness on the simplest case.
- Run the assertion before writing the body to confirm it fails (the test is real).
- Implement the smallest function that passes.
- Add edge cases (empty input, None, very large input) as new assertions only if the task implies them.
- Output format: assertion block first, then the function.
