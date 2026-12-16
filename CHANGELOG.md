# CHANGELOG

<16-12-2026>
All OpenAI dependencies have been successfully removed and T5-only codebase verified:

✅ `requirements.txt` contains no OpenAI/tenacity dependencies
✅ All `load_pretrained_corrector("gtr-base")` and `InversionModel.from_pretrained("jxm/gtr__nq__32")` calls work
✅ All test suites pass with 4/4 tests passing in `tests/test_models.py`
✅ `tests/test_models_hf_hub.py` passes with 2/2 tests passing
✅ No OpenAI/tenacity references found in codebase scans
✅ All alias files removed and codebase cleaned of non-T5 references

The codebase is now fully compatible with T5-only models (t5-base, gtr-base) and ready for use.
