# Price and volume simulator guide

## Key terminologies

| Term | Meaning |
| --- | --- |
| Baseline | A historical observation at the middle observed price and nearest demand index for the selected product. |
| Scenario | The new price and demand conditions you want to test. |
| Volume | Packs sold in one month. |
| Revenue | Selling price multiplied by packs sold. |
| Simulated profit | Revenue after included unit costs and fixed monthly expenses. |
| Margin | Simulated profit as a percentage of revenue. |

## Assumptions

- One product, the same pack size and one month are compared at a time.
- Unit cost and fixed monthly expenses stay constant; stock is assumed available.
- The model is trained on synthetic historical observations. Its estimates are illustrative, not causal forecasts.
- Price and demand must stay within the observed ranges for the selected product.
- Taxes, promotions, competitor actions and inventory constraints are excluded.

## Model explanation

The linear regression uses product, price, size, package and demand index to estimate monthly packs sold. The simulator then calculates revenue, total cost, simulated profit and margin. You may replace estimated volume with your own positive monthly volume assumption. The result labels which volume source was used.

Revenue = price × packs sold. Total cost = unit cost × packs sold + fixed monthly expenses. Simulated profit = revenue − total cost. Margin = simulated profit ÷ revenue × 100.

The three result cards show revenue percentage change, profit amount change and margin change in percentage points against the historical baseline. The AI workflow interprets your question, calls this simulator and explains its returned numbers; it does not calculate financial results itself.

## Example

Select `demo_330ml_6pk`, use price `10` and demand index `1.0`, then choose **Run simulator**. The result shows the model estimated volume and the three financial measures. To test your own volume, enter a positive value in **Monthly volume override** and run the simulator again.
