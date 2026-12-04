# Lumen Robotics — Information Security Policy

*Fictional company. Sample document for the RAG Assistant demo.*

## Accounts and passwords

All company accounts must use single sign-on through our identity provider. Passwords must be at least 14 characters long and must be stored in the company password manager, 1Password. Reusing a company password on any other service is forbidden.

Multi-factor authentication is mandatory for every account. Hardware security keys (FIDO2) are required for engineers with production access; other employees may use an authenticator app. SMS codes are not allowed as a second factor.

## Devices

Company laptops must have full-disk encryption enabled, an automatic screen lock after 5 minutes of inactivity, and the endpoint security agent installed. Operating-system security updates must be installed within 7 days of release.

Personal devices may be used only for email and chat, through the managed mobile apps. Source code and customer data must never be stored on personal devices.

## Data classification

Data is classified into three levels. Public data can be shared freely. Internal data is for employees and contractors only. Confidential data includes customer personal data, robot telemetry linked to a customer, credentials and unreleased financial results. Confidential data must be encrypted at rest and in transit, and may only be shared with people who need it for their work.

## Production access

Access to production systems is granted just-in-time through the access portal and expires automatically after 8 hours. Every production session is logged. Access requests must reference a ticket.

## Incident response

Anyone who suspects a security incident — a lost device, a phishing email that was clicked, or leaked credentials — must report it immediately in the #security-incidents channel or by emailing security@lumen.example. Do not try to investigate on your own.

The security team acknowledges reports within 30 minutes during business hours and within 2 hours outside them. Incidents that affect customer data are escalated to the CTO, and affected customers are notified within 72 hours, as required by LGPD and GDPR.

## Phishing simulations and training

All employees complete security awareness training during onboarding and once per year afterwards. The security team runs quarterly phishing simulations; employees who click a simulated link get a short refresher module.
