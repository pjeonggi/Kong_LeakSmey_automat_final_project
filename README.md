# FIFA World Cup Predictor

This project trains a FIFA World Cup outcome predictor from the historical match data in the data folder and produces predictions for scheduled fixtures in the prediction folder.

## Files
- data/: historical rankings, match results, and World Cup summary data.
- model/predict_fifa.py: training and prediction workflow.
- prediction/: input prediction files for upcoming matches.
- output/: generated accuracy chart and metrics.

## Run
From the project root:

```bash
python model/predict_fifa.py --prediction-file prediction/ddmmyy_fifa_prediction.csv
```