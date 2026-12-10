-- ============================================================
-- PROJECT: TELECOM CUSTOMER CHURN ANALYSIS
-- DATABASE: customer_churn
-- TABLE: customers
-- DATASET: IBM Telco Customer Churn
-- TOTAL RECORDS: 7043
-- ============================================================

USE customer_churn;

-- 1. DATASET OVERVIEW
SELECT COUNT(*) AS total_customers
FROM customers;

SELECT * FROM customers LIMIT 10;

-- 2. CUSTOMER CHURN DISTRIBUTION
SELECT
    Churn,
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM customers), 2)
        AS percentage
FROM customers
GROUP BY Churn;

-- 3. OVERALL CHURN RATE
SELECT
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_percentage
FROM customers;

-- 4. CHURN BY CONTRACT TYPE
SELECT
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY Contract
ORDER BY churn_rate DESC;

-- 5. CHURN BY INTERNET SERVICE
SELECT
    InternetService,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY InternetService
ORDER BY churn_rate DESC;

-- 6. CHURN BY PAYMENT METHOD
SELECT
    PaymentMethod,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate DESC;

-- 7. CHURN BY CUSTOMER TENURE
SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE '49-72 Months'
    END AS tenure_group,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY tenure_group
ORDER BY churn_rate DESC;

-- 8. AVERAGE MONTHLY CHARGES BY CHURN
SELECT
    Churn,
    COUNT(*) AS total_customers,
    ROUND(AVG(MonthlyCharges), 2) AS average_monthly_charges
FROM customers
GROUP BY Churn;

-- 9. AVERAGE TENURE AND TOTAL CHARGES BY CHURN
SELECT
    Churn,
    ROUND(AVG(tenure), 2) AS average_tenure,
    ROUND(AVG(TotalCharges), 2) AS average_total_charges
FROM customers
GROUP BY Churn;

-- 10. CHURN BY SENIOR CITIZEN STATUS
SELECT
    SeniorCitizen,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY SeniorCitizen;

-- 11. CHURN BY PARTNER STATUS
SELECT
    Partner,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY Partner;

-- 12. CHURN BY DEPENDENTS STATUS
SELECT
    Dependents,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY Dependents;

-- 13. CHURN BY GENDER
SELECT
    gender,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0 / COUNT(*), 2
    ) AS churn_rate
FROM customers
GROUP BY gender;

-- ============================================================
-- KEY BUSINESS FINDINGS
-- Overall churn rate: 26.54%
-- Month-to-month contract churn: 42.71%
-- Fiber optic churn: 41.89%
-- Electronic check churn: 45.29%
-- Churn among 0-12 month customers: 47.44%
-- Average monthly charges of churned customers: $74.44
-- Average tenure of churned customers: 17.98 months
-- ============================================================
