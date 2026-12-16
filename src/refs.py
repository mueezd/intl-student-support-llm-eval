"""Reference list used in the notebooks' rationale paragraphs.

Every entry records how it was checked in this project:
- "full text": the quoted passage was read in the paper's full text (via Consensus full-text excerpts).
- "abstract": only the abstract was read; the quote comes from the abstract.
- "docs": official software documentation.
Quotes are copied exactly. Do not add a reference here without a checked quote.
"""

REFS = {
    "calderon2025": {
        "cite": "Calderon, Reichart & Dror (2025)",
        "full": "Calderon, N., Reichart, R., & Dror, R. (2025). The Alternative Annotator Test for LLM-as-a-Judge: How to statistically justify replacing human annotators with LLMs. Proceedings of ACL 2025 (Long Papers).",
        "doi": "10.18653/v1/2025.acl-long.782", "checked": "full text",
        "quotes": ["there is no standard or rigorous procedure to determine whether LLMs can replace human annotators",
                   "it involves comparing the LLM to a small group of human annotators (at least three) on a modest subset of examples (between 50 and 100)",
                   "when factoring in the cost-benefit and efficiency advantages of LLM annotations, they should be as good as or better than human annotations"]},
    "bavaresco2025": {
        "cite": "Bavaresco et al. (2025)",
        "full": "Bavaresco, A., Bernardi, R., et al. (2025). LLMs instead of human judges? A large scale empirical study across 20 NLP evaluation tasks. Proceedings of ACL 2025 (Short Papers).",
        "doi": "10.18653/v1/2025.acl-short.20", "checked": "abstract",
        "quotes": ["LLMs should be carefully validated against human judgments before being used as evaluators"]},
    "steinert2024": {
        "cite": "Steinert et al. (2024)",
        "full": "Steinert, S., Ruf, V., et al. (2024). A refined approach for evaluating small datasets via binary classification using machine learning. PLoS ONE.",
        "doi": "10.1371/journal.pone.0301276", "checked": "abstract",
        "quotes": ["a repeated nested cross-validation is almost free of biases and yields reliable results that are only slightly dependent on chance",
                   "The approach includes a non-parametric permutation test as a method to quantify the probability of the results generalising to new data",
                   "the Matthews correlation coefficient exhibits the lowest bias and chance for coincidentally good results",
                   "it is essential to avoid several biases when analysing small datasets using machine learning"]},
    "ghasemzadeh2024": {
        "cite": "Ghasemzadeh, Hillman & Mehta (2024)",
        "full": "Ghasemzadeh, H., Hillman, R. E., & Mehta, D. D. (2024). Toward generalizable machine learning models in speech, language, and hearing sciences: Estimating sample size and reducing overfitting. Journal of Speech, Language, and Hearing Research.",
        "doi": "10.1044/2023_jslhr-23-00273", "checked": "abstract",
        "quotes": ["the nested 10-fold cross-validation method resulted in the highest statistical confidence and power while also providing an unbiased estimate of accuracy"]},
    "han2024": {
        "cite": "Han et al. (2024)",
        "full": "Han, R., Walter, Z. C., et al. (2024). First-year domestic and international university students' knowledge and use of mental health services and self-care practices in Australia. Australian Psychologist.",
        "doi": "10.1080/00050067.2024.2410195", "checked": "abstract",
        "quotes": ["Compared with international students, domestic students had greater awareness, confidence, and engagement in mental health services, and better self-care knowledge"]},
    "sanci2022": {
        "cite": "Sanci et al. (2022)",
        "full": "Sanci, L. A., Williams, I., et al. (2022). Towards a health promoting university: descriptive findings on health, wellbeing and academic performance amongst university students in Australia. BMC Public Health.",
        "doi": "10.1186/s12889-022-14690-9", "checked": "full text",
        "quotes": ["fewer international students were aware of the broad range of support services available at the university compared with local students, except for the International Student Support team"]},
    "ngo2026": {
        "cite": "Ngo et al. (2026)",
        "full": "Ngo, L., Sanci, L. A., et al. (2026). A cross-sectional investigation of university students' mental health service awareness and use. Higher Education Research & Development.",
        "doi": "10.1080/07294360.2026.2670665", "checked": "abstract",
        "quotes": ["international students had higher odds of not being aware of the university-provided psychological service (OR: 2.76; 95% CI: 2.41–3.16; p < 0.0001)"]},
    "olisaeloka2026": {
        "cite": "Olisaeloka et al. (2026)",
        "full": "Olisaeloka, L., Richardson, C. G., et al. (2026). Safety mechanisms and risk mitigation in generative AI mental health chatbots: A systematic scoping review. Healthcare, 14(10), 1395.",
        "doi": "10.3390/healthcare14101395", "checked": "full text",
        "quotes": ["human oversight was limited", "Crisis referral protocols varied in rigour but were mostly underdeveloped",
                   "More feasible alternatives could include layered content filtering and risk classifier models that triage conversations, flag elevated risk for targeted human review"]},
    "vach2025": {
        "cite": "Vach et al. (2025)",
        "full": "Vach, M., Gliem, M., et al. (2025). Evaluating retrieval augmented generation-enhanced large language models for question answering on German neurovascular guidelines. Clinical Neuroradiology.",
        "doi": "10.1007/s00062-025-01562-z", "checked": "full text",
        "quotes": ["Retrieval errors were the primary cause of incorrect answers (80%)",
                   "For retrieval, BM25 achieved the highest accuracy (82.0%), outperforming vector-based methods like \"BAAI/bge-m3\" (78.4%)",
                   "The reasons for incorrect answers were categorized into three classes: “retrieval”, “reasoning” and “question phrasing.”"]},
    "masanneck2025": {
        "cite": "Masanneck, Meuth & Pawlitzki (2025)",
        "full": "Masanneck, L., Meuth, S. G., & Pawlitzki, M. (2025). Evaluating base and retrieval augmented LLMs with document or online support for evidence based neurology. npj Digital Medicine.",
        "doi": "10.1038/s41746-025-01536-y", "checked": "abstract",
        "quotes": ["RAG improved accuracy compared to base models but still produced potentially harmful answers"]},
    "wu2024": {
        "cite": "Wu, Wu & Zou (2024)",
        "full": "Wu, K., Wu, E., & Zou, J. (2024). ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence. Advances in Neural Information Processing Systems (NeurIPS 2024).",
        "doi": "10.52202/079017-1053", "checked": "abstract",
        "quotes": ["LLMs are susceptible to adopting incorrect retrieved content, overriding their own correct prior knowledge over 60% of the time"]},
    "gallegos2024": {
        "cite": "Gallegos et al. (2024)",
        "full": "Gallegos, I. O., Rossi, R. A., et al. (2024). Bias and fairness in large language models: A survey. Computational Linguistics.",
        "doi": "10.1162/coli_a_00524", "checked": "full text",
        "quotes": ["Pairs are typically used to represent a counterfactual state, formed by perturbing a social group in a sentence while maintaining all other words"]},
    "an2024": {
        "cite": "An et al. (2024)",
        "full": "An, H., Acquaye, C., et al. (2024). Do large language models discriminate in hiring decisions on the basis of race, ethnicity, and gender? Proceedings of ACL 2024 (Short Papers).",
        "doi": "10.18653/v1/2024.acl-short.37", "checked": "abstract",
        "quotes": ["the comparative acceptance rates by group vary under different templatic settings, suggesting that LLMs' race- and gender-sensitivity may be idiosyncratic and prompt-sensitive"]},
    "topp2015": {
        "cite": "Topp et al. (2015)",
        "full": "Topp, C. W., Østergaard, S. D., et al. (2015). The WHO-5 Well-Being Index: A systematic review of the literature. Psychotherapy and Psychosomatics. (Older than 5 years; cited as the standard reference for the instrument.)",
        "doi": "10.1159/000376585", "checked": "full text",
        "quotes": ["Using a WHO-5 cut-off score of ≤ 50 is recommendable when screening for clinical depression",
                   "the WHO-5 cut-off score was ≤ 28, which more restrictively equals the level of well-being among patients with DSM-IV major depression"]},
    "domenech2025": {
        "cite": "Domenech et al. (2025)",
        "full": "Domenech, A., Kasujee, I., et al. (2025). Systematic review of the use of the WHO-5 Well-Being Index across different disease areas. Advances in Therapy.",
        "doi": "10.1007/s12325-025-03266-9", "checked": "full text",
        "quotes": ["it is recommended to multiply the raw score by 4; however, there is no consensus and both scores (0–25 and 0–100) are used synonymously"]},
    "sklearn_sgkf": {
        "cite": "scikit-learn developers (2026a)",
        "full": "scikit-learn developers. scikit-learn 1.10 documentation: sklearn.model_selection.StratifiedGroupKFold (accessed December 2026).",
        "doi": None, "url": "https://scikit-learn.org/1.10/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html",
        "checked": "docs", "quotes": ["Each group will appear exactly once in the test set across all folds"]},
    "sklearn_pts": {
        "cite": "scikit-learn developers (2026b)",
        "full": "scikit-learn developers. scikit-learn 1.10 documentation: sklearn.model_selection.permutation_test_score (accessed December 2026). Its groups argument restricts permutation to within groups.",
        "doi": None, "url": "https://scikit-learn.org/1.10/modules/generated/sklearn.model_selection.permutation_test_score.html",
        "checked": "docs", "quotes": []},
}


def cite(key: str) -> str:
    return REFS[key]["cite"]


def q(key: str, i: int = 0) -> str:
    """Return the quoted passage in quotation marks with the citation."""
    r = REFS[key]
    return f"“{r['quotes'][i]}” ({r['cite']}; {r['checked']})"


def reference_list(keys: list[str]) -> str:
    lines = []
    for k in sorted(set(keys), key=lambda k: REFS[k]["full"]):
        r = REFS[k]
        link = f"[doi:{r['doi']}](https://doi.org/{r['doi']})" if r.get("doi") else f"[link]({r['url']})"
        lines.append(f"- {r['full']} {link}. *Checked: {r['checked']}.*")
    return "\n".join(lines)
