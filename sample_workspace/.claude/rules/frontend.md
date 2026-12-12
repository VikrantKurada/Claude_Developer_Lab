---
paths: "web/**/*.{ts,tsx}"
---

# Front-desk screen

<!-- LEARNER NOTE: the pattern uses brace expansion to match two extensions.
     It is written in quotes. That is the safe habit for a pattern: YAML
     gives a special meaning to a value that STARTS with a character such as
     "*", "{" or "[", and quotes switch that off. -->

- Function components only, one component per file.
- No `any`. Type every prop.
- Show money by formatting cents at the edge: `formatCents(1850)`.
- Text shown to customers goes through the `labels` object, not inline.
- Use `pnpm`, never npm or yarn.
