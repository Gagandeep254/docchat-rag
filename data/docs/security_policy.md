# Kestrelbase Security and Data Protection Policy

This policy explains how Kestrelbase protects customer data. It is reviewed every 12 months by the Security team and was last updated in January 2026.

## Certifications and compliance

Kestrelbase holds a SOC 2 Type II report, renewed annually, and is certified to ISO/IEC 27001:2022. The platform is GDPR compliant, and a Data Processing Agreement (DPA) is available to every paying customer on request. Kestrelbase is not HIPAA compliant and must not be used to store protected health information.

## Encryption

- **In transit:** all traffic uses TLS 1.3; TLS 1.0 and 1.1 are disabled. HSTS is enforced on all domains.
- **At rest:** all customer data, including backups, is encrypted with AES-256.
- **Key management:** encryption keys are stored in a cloud key-management service and rotated every 90 days. Enterprise customers can bring their own keys (BYOK).

## Data residency

Customer data is hosted in the United States (us-east) by default. Enterprise customers can choose EU hosting (Frankfurt, Germany) at contract time. Moving an existing workspace between regions requires a migration that is scheduled with support and can take up to 5 business days.

## Backups and recovery

Production databases are backed up every 6 hours. Backups are retained for 35 days and are stored in a separate region from the primary data. The recovery point objective (RPO) is 6 hours and the recovery time objective (RTO) is 4 hours. Restore drills are performed every quarter.

## Access control

### Customer-side controls
All plans support two-factor authentication (2FA) using authenticator apps or hardware security keys; SMS codes are not supported. Workspace admins on Business and Enterprise plans can enforce 2FA for all members and configure SAML SSO with providers such as Okta, Microsoft Entra ID and Google Workspace. Sessions expire after 14 days of inactivity by default; admins can shorten this to as little as 1 hour.

### Employee access
Kestrelbase employees cannot access customer content by default. Support engineers may view a workspace only after the customer grants time-limited access from the admin console, and every such access is written to the customer's audit log. Production access requires hardware security keys and is reviewed monthly.

## Password requirements

Passwords must be at least 12 characters long and are checked against a list of known breached passwords. Passwords are hashed with Argon2id. After 10 failed sign-in attempts, the account is locked for 15 minutes.

## Vulnerability management

Kestrelbase runs an annual third-party penetration test and continuous automated dependency scanning. Critical vulnerabilities are patched within 72 hours and high-severity vulnerabilities within 14 days. A public bug bounty programme pays between $100 and $10,000 depending on severity; reports go to security@kestrelbase.example.

## Incident response

Security incidents are triaged 24/7 by an on-call security engineer. If a breach affects customer personal data, Kestrelbase notifies affected customers without undue delay and in any case within 72 hours of confirming the breach, in line with GDPR. A post-incident report is shared within 10 business days.

## Data deletion

When a workspace is deleted, its data is removed from production systems within 30 days and from backups once the 35-day backup retention window expires. Customers can export all of their data as JSON or CSV at any time from the admin console.
