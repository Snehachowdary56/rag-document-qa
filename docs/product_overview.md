# Nimbus Analytics — Product Overview

Nimbus Analytics is a cloud platform that helps small and mid-sized teams turn
raw event data into dashboards without writing code. It was first released in
2024 and is used by over 1,200 companies.

## Core features
- **Pipelines**: connect a data source (Postgres, MySQL, CSV upload, or a REST
  webhook) and Nimbus ingests new rows automatically every 15 minutes.
- **Dashboards**: drag-and-drop charts, filters, and KPI tiles. Dashboards can
  be shared with a private link or embedded in another web page.
- **Alerts**: send an email or Slack message when a metric crosses a threshold.
- **AI Assistant**: ask a question in plain English and Nimbus suggests a chart
  and the query behind it.

## Architecture
Nimbus runs on AWS. Ingested data is stored in a columnar warehouse, and
dashboards query a read replica so that reporting never slows down ingestion.

## Supported regions
Data can be hosted in Canada (ca-central-1), the United States (us-east-1), or
the European Union (eu-west-1). The region is chosen when an account is created
and cannot be changed afterward.
