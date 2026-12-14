# CampusMatch

CS 441, Fall 2026 - Kevin Hao Yang (kevinhy2).

A small housing recommendation project using 170 actual apartment offers from Green Street Realty, JSM, University Group, Smile and MHM, plus a disclosed 152-profile generated preference dataset. The model predicts apartment A versus B from a student's preferences, then ranks eligible offers using average predicted pairwise wins.

The comparison includes four methods: preference-weighted rules, logistic regression, random forest, and gradient boosted trees. The main training entry point saves the original three-method experiment. The boosted-tree comparison uses the same split and features, with settings chosen on validation. The earlier three test scores were already available when boosted trees were evaluated.

## Main files

- data/student_profiles.csv: 152 profiles, 57 fields and varied informal summaries.
- data/comparison_responses.csv: 1,824 responses, twelve per profile.
- data/student_responses.jsonl: all responses nested under each profile.
- data/listings.csv: actual offers with sources and canonical building splits.
- results/test_results.csv: original comparison of rules, logistic regression, and random forest.
- experiments/boosted_trees/results/model_comparison.csv: all four methods on the same test split.
- experiments/boosted_trees/results/four_model_comparison.png: updated test results chart.
- reports/CampusMatch_Report.pdf: archived local report from the original three-method experiment.
- CampusMatch_Analysis.ipynb: short analysis using saved results.
- data/data_dictionary.csv and DATA_CARD.md: field definitions and provenance.

## Run

Python 3.12 was tested. From this folder:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python recommend.py --profile data/example_profile.json
python app.py
```

Open http://127.0.0.1:8000 for the local recommender. Set a profile or import a JSON from survey/CampusMatch_Preference_Survey.html. The blank form can be opened directly for preference intake; it sends no responses to an external service. The app uses the frozen validation-selected model. It filters hard requirements and shows source links, known costs and approximate walks; unsupported lifestyle preferences remain questions to verify.

## Experiment

Profiles split into 106 train, 23 validation and 23 test. Canonical apartment buildings are also disjoint. Training pairs are mirrored for orientation balance. Three logistic C values and six forest settings are compared only on validation. The test report compares accuracy on binary answers and NDCG@5 on separate eight-offer rankings. Ties/skips are preserved in the data and excluded from binary scoring. The forest was selected on validation; the report retains that choice even though logistic regression has the strongest final test score.

To reproduce the boosted-tree comparison, run `python experiments/boosted_trees/compare_boosted_trees.py --project . --output ./boosted_reproduction`.

To regenerate the dataset without overwriting saved final outputs, copy the repository to a fresh folder, then:

```bash
python generate_data.py --output ../reproduced_data
```

To refit from the same frozen data, make a fresh repository copy and remove its results/ and models/ output folders, then run python train.py. Do not change the seed or regenerate labels to seek a target score. build_report.py and build_notebook.py only read saved measurements. All reported scores describe the stated simulation, not a measured human cohort.

## Transfer to GitHub

Unzip the complete project, create an empty GitHub repository, then run:

```bash
git init
git add .
git commit -m "Add CampusMatch project and documented dataset"
git branch -M main
git remote add origin YOUR_ACTUAL_GITHUB_REPOSITORY_URL
git push -u origin main
```

Data and model files are small enough for ordinary Git; no external download is required. Keep model outputs tracked so graders can inspect the results without rerunning training. Review DATA_CARD.md and the code before publishing.

## Submission checklist

- The report includes Kevin Hao Yang / kevinhy2 and sole-member contributions.
- Add the real repository URL to the code section and its data folder URL to the data section. These are required and remain pending.
- Add the student's own publicly viewable 5-6 minute video. The course prohibits AI-generated slides/video; none are included.
- Review and disclose assistance accurately. No grade or rubric score is guaranteed.

The implementation, generated preference data, analysis and report were prepared with ChatGPT/Codex assistance. Existing apartment facts retain their original source links. Generated scenario writing is not evidence of actual student recruitment.
