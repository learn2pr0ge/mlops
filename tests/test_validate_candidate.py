from src.models.validate_candidate import AUC_TOLERANCE, quality_passed


class TestValidateCandidate:
    ## Тесты критерия качества кандидата перед деплоем (этап 7.3)

    def test_first_run_passes(self):
        ## Тест: если champion ещё нет, кандидат всегда проходит
        assert quality_passed(0.5, None) is True

    def test_candidate_better_passes(self):
        ## Тест: кандидат лучше champion — проходит
        assert quality_passed(0.80, 0.77) is True

    def test_candidate_slightly_worse_within_tolerance(self):
        ## Тест: кандидат чуть хуже, но в пределах допуска — проходит
        assert quality_passed(0.77 - AUC_TOLERANCE / 2, 0.77) is True

    def test_candidate_much_worse_fails(self):
        ## Тест: кандидат заметно хуже champion — не проходит
        assert quality_passed(0.70, 0.77) is False
