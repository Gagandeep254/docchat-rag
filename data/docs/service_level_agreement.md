# Kestrelbase Service Level Agreement (SLA)

This SLA applies to customers on the Business and Enterprise plans. Free and Team plans are provided without an uptime commitment.

## Uptime commitment

| Plan | Monthly uptime commitment |
|---|---|
| Business | 99.9% |
| Enterprise | 99.95% |

Uptime is measured per calendar month as the percentage of minutes in which the web application and the REST API are available, excluding scheduled maintenance.

## Scheduled maintenance

Scheduled maintenance is announced at least 72 hours in advance on the status page (status.kestrelbase.example) and takes place on Sundays between 02:00 and 05:00 UTC. Scheduled maintenance is limited to 4 hours per month; any maintenance beyond that counts as downtime.

## Service credits

If Kestrelbase misses the uptime commitment, the customer receives a service credit as a percentage of the monthly fee for the affected month:

| Monthly uptime | Service credit |
|---|---|
| Below commitment but at least 99.0% | 10% |
| Below 99.0% but at least 95.0% | 25% |
| Below 95.0% | 50% |

Credits must be requested within 30 days of the end of the affected month by contacting support. Credits are applied to future invoices and are not paid out in cash. The total credit for a month cannot exceed 50% of that month's fee.

## Exclusions

The SLA does not cover downtime caused by: the customer's own systems or internet connection, misuse of the service, force majeure events, suspension for non-payment, or features labelled as beta.

## Support response times

| Severity | Description | Business first response | Enterprise first response |
|---|---|---|---|
| Sev 1 | Service unavailable for all users | 1 hour, 24/7 | 15 minutes, 24/7 |
| Sev 2 | Major feature degraded, no workaround | 4 business hours | 1 hour, 24/7 |
| Sev 3 | Minor issue or workaround available | 1 business day | 4 business hours |
| Sev 4 | Question or feature request | 2 business days | 1 business day |

Business hours are 08:00 to 18:00, Monday to Friday, in the customer's chosen support region (Americas, EMEA or APAC).

## Status page and incident communication

Kestrelbase publishes real-time availability on its status page. During a Sev 1 incident, updates are posted at least every 30 minutes until the incident is resolved, and a root-cause analysis (RCA) is published within 5 business days.
