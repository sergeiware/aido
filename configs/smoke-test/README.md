# Smoke Test Configs (Locked Models)

Configs for A/B comparative smoke testing. Every model is pinned to a single
choice (no fallback chains) so two runs with different `--craft` settings
produce directly comparable results.

## Usage

```bash
# A/B test at normal depth:
hlg research "query" -d normal -c configs/smoke-test/normal.yaml --craft brief
hlg research "query" -d normal -c configs/smoke-test/normal.yaml --craft dual

# A/B test at deep depth:
hlg research "query" -d deep -c configs/smoke-test/deep.yaml --craft brief
hlg research "query" -d deep -c configs/smoke-test/deep.yaml --craft dual
```

## Rules

1. Both runs MUST use the **same query** (copy-paste, not retype)
2. Both runs MUST use the **same config file** (only `--craft` differs)
3. Run **back-to-back** to minimize quota/capacity variance
4. After both runs, verify model usage matches:
   `grep "OK content=" ~/.hlg/logs/<id>.log | sed 's/.*] //' | cut -d' ' -f1 | sort | uniq -c`
5. Document results in `docs/plans/hlg/dual-strategist-smoke-test.md`

## Index

| File | Description | Keywords |
|------|-------------|----------|
| [quick.yaml](quick.yaml) | Quick depth, locked: sonnet + gemini-3-flash-medium API | smoke test, quick, locked models |
| [normal.yaml](normal.yaml) | Normal depth, locked: opus + gemini-3-flash-medium API | smoke test, normal, locked models |
| [thorough.yaml](thorough.yaml) | Thorough depth, locked: opus + gemini-3-flash-medium API | smoke test, thorough, locked models |
| [deep.yaml](deep.yaml) | Deep depth, locked: opus + gemini-3-flash-medium API | smoke test, deep, locked models |
