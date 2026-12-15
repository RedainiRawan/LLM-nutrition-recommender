# Energy estimation implementation and references

## Implemented method

The software uses a two-step deterministic estimate:

1. Estimate resting metabolic rate (RMR) with the rounded Mifflin–St Jeor equation using actual body weight.
2. Multiply RMR by one configured physical-activity factor to estimate total daily energy needs.

The term **RMR** is used throughout the code. The equation is not labelled BMR because the Mifflin–St Jeor equation predicts resting energy expenditure/resting metabolic rate rather than a directly measured basal metabolic rate.

## Physical-activity categories

The Academy of Nutrition and Dietetics activity-factor ranges are:

| Category | Guideline range | Operational point used in code |
|---|---:|---:|
| Sedentary | 1.0 to <1.4 | 1.20 |
| Low active | 1.4 to <1.6 | 1.50 |
| Active | 1.6 to <1.9 | 1.75 |
| Very active | 1.9 to <2.5 | 2.20 |

The point values are the arithmetic midpoints of the Academy ranges. This is an implementation-specific operational decision required to convert a categorical patient input into one deterministic number. The Academy guideline supports the ranges but does not require these exact point values.

Legacy patient values are normalised as follows:

- `lightly_active` → `low_active`
- `moderately_active` → `active`
- `extra_active` → `very_active`

## Primary references

Academy of Nutrition and Dietetics. (2022). *Adult Weight Management Evidence-Based Nutrition Practice Guideline*. Evidence Analysis Library. The current 2022 guideline framework includes adults with overweight or obesity and cardiometabolic disease; its energy-needs material retains the Mifflin–St Jeor and activity-factor recommendations from the 2014 energy-needs recommendation.

Mifflin, M. D., St Jeor, S. T., Hill, L. A., Scott, B. J., Daugherty, S. A., & Koh, Y. O. (1990). A new predictive equation for resting energy expenditure in healthy individuals. *The American Journal of Clinical Nutrition, 51*(2), 241–247. https://doi.org/10.1093/ajcn/51.2.241

National Academies of Sciences, Engineering, and Medicine. (2023). *Dietary Reference Intakes for Energy*. The National Academies Press. https://doi.org/10.17226/26818

## Supporting validation references

Frankenfield, D., Roth-Yousey, L., & Compher, C. (2005). Comparison of predictive equations for resting metabolic rate in healthy nonobese and obese adults: A systematic review. *Journal of the American Dietetic Association, 105*(5), 775–789. https://doi.org/10.1016/j.jada.2005.02.005

Frankenfield, D. C. (2013). Bias and accuracy of resting metabolic rate equations in non-obese and obese adults. *Clinical Nutrition, 32*(6), 976–982. https://doi.org/10.1016/j.clnu.2013.03.022

Compher, C., Frankenfield, D., Keim, N., & Roth-Yousey, L. (2006). Best practice methods to apply to measurement of resting metabolic rate in adults: A systematic review. *Journal of the American Dietetic Association, 106*(6), 881–903. https://doi.org/10.1016/j.jada.2006.02.009

## Methodological limitation

The estimated total energy need remains an approximation. The activity category is based on the patient-provided category rather than an objective activity monitor, and the midpoint selection is operational. Any downstream energy-derived meal target therefore inherits uncertainty from the RMR estimate and activity-category assignment. Fixed carbohydrate ceilings are not affected by this particular uncertainty, whereas energy-derived targets such as saturated fat and advisory fibre/macronutrient reference amounts are affected.
