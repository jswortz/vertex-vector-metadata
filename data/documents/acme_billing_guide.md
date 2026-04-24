# ACME Billing and Usage Guide

## Overview

ACME Billing manages subscriptions, invoices, payment methods, and usage-based pricing across all ACME platform services. This guide covers how billing works, how to manage your account, and how to optimize costs.

## Subscription Tiers

### Free Tier
- 10,000 API calls per month
- 1 GB storage
- Community support
- Single user
- No SLA guarantee

### Professional Tier ($49/month)
- 500,000 API calls per month
- 50 GB storage
- Email support with 24-hour response time
- Up to 10 team members
- 99.9% uptime SLA

### Enterprise Tier (Custom pricing)
- Unlimited API calls
- Unlimited storage
- Dedicated support engineer
- Unlimited team members
- 99.99% uptime SLA
- Custom data residency requirements
- SOC 2 Type II compliance reports

## Usage-Based Pricing

Beyond the included quotas, usage is billed per unit:

| Resource | Unit | Price |
|----------|------|-------|
| API Calls | per 1,000 | $0.50 |
| Storage | per GB/month | $0.10 |
| Bandwidth | per GB | $0.08 |
| Compute (GPU) | per hour | $2.50 |
| Embeddings | per 1,000 tokens | $0.01 |

Usage is metered in real-time and aggregated daily. You can view current usage in the Billing Dashboard under Usage > Current Period.

## Invoice Management

Invoices are generated on the 1st of each month and include:
- Base subscription fee
- Overage charges from the previous month
- Any applied credits or discounts
- Tax (varies by jurisdiction)

Invoices are available in PDF format from the Billing Dashboard. They can also be retrieved programmatically:

```python
from acme_sdk import BillingClient

billing = BillingClient(api_key="ak_live_xxxx")
invoices = billing.list_invoices(year=2025)
for inv in invoices:
    print(f"{inv.period}: ${inv.total:.2f} - {inv.status}")
```

## Payment Methods

ACME Billing accepts:
- Credit/debit cards (Visa, Mastercard, Amex)
- ACH bank transfers (US only)
- Wire transfers (Enterprise tier)
- AWS Marketplace billing
- GCP Marketplace billing

To update your payment method, navigate to Billing > Payment Methods in the Admin Console.

## Cost Optimization

### Reserved Capacity
Purchase reserved capacity for predictable workloads. Reserved pricing offers 30-40% savings over on-demand rates with 1-year or 3-year commitments.

### Budget Alerts
Set budget alerts to receive notifications when spending approaches thresholds:
- 50% of budget — informational email
- 80% of budget — warning email + Slack notification
- 100% of budget — critical alert + optional auto-pause

### Resource Tagging
Tag resources with cost centers, projects, or teams to track spending allocation. Tags propagate to invoice line items for chargeback reporting.

## Refund Policy

Refunds are processed within 5-10 business days. Eligible scenarios include service outages exceeding SLA guarantees, billing errors, and cancellations within the 14-day trial period. Contact support@acme.dev for refund requests.
