# Publish the credit-risk demo

The public snapshot contains code, aggregate evaluation results, a trained
pipeline, and a reproducible synthetic dashboard fixture. It omits Kaggle
applicant rows, test IDs, and notebook output. The original research checkout
retains the files needed for local reproduction under the competition rules.

The demo uses the saved pipeline to score synthetic inputs and computes SHAP
for those inputs. Outcomes on the dashboard fixture are simulated. The separate
hold-out tables remain the source for measured model performance.

1. **Where did the demo rows come from?** A deterministic generator supplies synthetic applicant attributes without reading the competition data.
2. **Are the fixture probabilities fabricated?** The saved model computes the probabilities and SHAP contributions from the synthetic inputs.
3. **Can demo policy costs validate the model?** They illustrate threshold behavior. Use the aggregate hold-out report for measured results.
4. **Why are test IDs excluded?** They identify rows in the restricted competition dataset. The reproduction workflow regenerates the split locally.
5. **How is the hosted model checked?** Tests compare served probabilities with the synthetic fixture and exercise the prediction and explanation endpoints.
