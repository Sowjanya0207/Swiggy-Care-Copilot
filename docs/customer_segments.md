# Customer Segmentation Report

## 1. Overview

Customer segmentation was performed using K-Means clustering on three customer-level features:

- Orders in the last 90 days
- Average order value (INR)
- Customer tenure (days)

The customer data was standardised using StandardScaler before clustering.

Based on inertia and silhouette scores, K=3 was selected.

The final model divided 1,048 customers into three segments.

## 2. Segment Profiles

| Segment | Customers | Average Orders | Average Order Value (INR) | Average Tenure (Days) | Refund Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| 2 | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

## 3. Business Interpretation

**Segment 0 – New / Occasional Customers**

These customers have relatively short tenure and low ordering frequency. Retention campaigns and repeat-order incentives may help improve engagement.

**Segment 1 – Loyal / Frequent Customers**

These customers order frequently and have the longest average tenure. Their refund rate is the lowest among the three segments. Loyalty programmes may help retain them.

**Segment 2 – High-Spending Customers**

These customers have the highest average order value and the highest refund rate. Improving service quality and investigating refund reasons may help protect this customer group.

## 4. Key Findings

- Segment 1 represents the largest customer group.
- Segment 2 has the highest average order value and refund rate.
- Segment 0 has the shortest average customer tenure.
- Segment 1 has the lowest refund rate.

## 5. Conclusion

K-Means clustering identified three distinct customer groups based on ordering frequency, spending behaviour, and customer tenure. These segments provide useful insights for customer retention, loyalty programmes, and refund-risk monitoring.