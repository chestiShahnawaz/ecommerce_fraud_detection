-- Target File: sql/extract_features.sql
-- Purpose: Extract core transactional records linked to user profiles and calculate behavioral velocity metrics.

WITH transaction_velocity AS (
    SELECT 
        transaction_id,
        user_id,
        timestamp,
        amount,
        device_type,
        ip_address,
        is_fraud,
        -- Calculate the time delta between the current transaction and the user's previous transaction
        LAG(timestamp) OVER(PARTITION BY user_id ORDER BY timestamp) AS prev_tx_timestamp,
        -- Compute a rolling 3-transaction moving average amount for each user
        AVG(amount) OVER(
            PARTITION BY user_id 
            ORDER BY timestamp 
            ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
        ) AS rolling_avg_amount_3tx
    FROM transactions
),

time_deltas AS (
    SELECT 
        v.*,
        -- Extract raw seconds elapsed since last transaction to catch rapid automation velocity attacks
        EPOCH(timestamp) - EPOCH(prev_tx_timestamp) AS seconds_since_last_tx
    FROM transaction_velocity v
)

SELECT 
    t.transaction_id,
    t.user_id,
    t.timestamp,
    t.amount,
    t.device_type,
    -- Feature Engineering: Compute ratio of current amount to historical rolling average
    COALESCE(t.amount / NULLIF(t.rolling_avg_amount_3tx, 0), 1.0) AS amount_to_historical_ratio,
    -- Handle first-time buyers gracefully where delta is null by imputing a large default constant (e.g., 999999)
    COALESCE(t.seconds_since_last_tx, 999999) AS seconds_since_last_tx,
    -- User profile dimensions
    u.country,
    EPOCH(t.timestamp) - EPOCH(u.signup_date) AS account_age_seconds,
    -- Cross-referencing malicious signals
    CASE WHEN b.blacklisted_ip IS NOT NULL THEN 1 ELSE 0 END AS is_blacklisted_ip,
    t.is_fraud
FROM time_deltas t
JOIN users u ON t.user_id = u.user_id
LEFT JOIN blacklist b ON t.ip_address = b.blacklisted_ip
ORDER BY t.timestamp ASC;