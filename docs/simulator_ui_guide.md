# Price and volume simulator guide

## Key terminologies

| Term | Meaning |
| --- | --- |
| Baseline | A historical observation at the middle observed price for the selected product under typical demand conditions. |
| Scenario | The new price you want to test. |
| Volume | Packs sold in one month. |
| Revenue | Selling price multiplied by packs sold. |
| Simulated profit | Revenue after included unit costs and fixed monthly expenses. |
| Margin | Simulated profit as a percentage of revenue. |

## Assumptions

- One product, the same pack size and one month are compared at a time.
- Unit cost and fixed monthly expenses stay constant; stock is assumed available.
- The model is trained on synthetic historical observations. Its estimates are illustrative, not causal forecasts.
- Price must stay within the observed range for the selected product. The simulator uses typical demand conditions.
- Taxes, promotions, competitor actions and inventory constraints are excluded.

## Model explanation

The linear regression uses product, price, size, package and typical demand conditions to estimate monthly packs sold. The simulator then calculates revenue, total cost, simulated profit and margin. You may replace estimated volume with your own positive monthly pack assumption. The result labels which volume source was used.

Revenue = price × packs sold. Total cost = unit cost × packs sold + fixed monthly expenses. Simulated profit = revenue − total cost. Margin = simulated profit ÷ revenue × 100.

The three result cards show revenue percentage change, profit amount change and margin change in percentage points against the historical baseline. The AI workflow interprets your question, calls this simulator and explains its returned numbers; it does not calculate financial results itself.

## Example

The app previews `demo_330ml_6pk` at prices `9` and `15` on opening. Both prices are within the configured $5–$20 demonstration range and are compared with the baseline. Change either price and choose **Compare prices** to run another comparison; prices outside $5–$20 are refused. This wider synthetic range does not establish real-world elasticity accuracy.
