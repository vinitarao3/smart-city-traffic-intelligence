-- Annual Traffic Analysis

SELECT
    strftime('%Y', date_time) AS Year,
    COUNT(*) AS Total_Records,
    COUNT(DISTINCT date_time) AS Unique_Hours,
    SUM(traffic_volume) AS Total_Traffic_Volume
FROM traffic
WHERE strftime('%Y', date_time)
      BETWEEN '2012' AND '2017'
GROUP BY Year
ORDER BY Year;


-- Year-on-Year Traffic Changes

WITH AnnualTraffic AS
(
    SELECT
        strftime('%Y', date_time) AS Year,
        SUM(traffic_volume) AS Total_Traffic
    FROM traffic
    WHERE strftime('%Y', date_time)
          BETWEEN '2012' AND '2017'
    GROUP BY Year
),
YearlyComparison AS
(
    SELECT
        Year,
        Total_Traffic,
        LAG(Total_Traffic) OVER (
            ORDER BY Year
        ) AS Previous_Year_Traffic
    FROM AnnualTraffic
)
SELECT
    Year,
    Total_Traffic,
    Previous_Year_Traffic,
    Total_Traffic - Previous_Year_Traffic
        AS Traffic_Change,
    ROUND(
        (Total_Traffic - Previous_Year_Traffic)
        * 100.0 / Previous_Year_Traffic, 2
    ) AS Percentage_Change
FROM YearlyComparison
ORDER BY Year;


-- Available Holidays

SELECT DISTINCT holiday
FROM traffic
WHERE holiday != 'None'
ORDER BY holiday;


-- Holiday Temperature Analysis

WITH HolidayDates AS (
    SELECT '2015-01-01' AS Holiday_Date,
           'New Year' AS Holiday_Name
    UNION ALL
    SELECT '2016-01-01', 'New Year'
    UNION ALL
    SELECT '2017-01-01', 'New Year'
    UNION ALL
    SELECT '2015-09-07', 'Labor Day'
    UNION ALL
    SELECT '2016-09-05', 'Labor Day'
    UNION ALL
    SELECT '2017-09-04', 'Labor Day'
),

HourlyTraffic AS (
    SELECT
        date_time,
        AVG(temp) AS Temperature,
        AVG(traffic_volume) AS Traffic_Volume
    FROM traffic
    GROUP BY date_time
)

SELECT
    h.Holiday_Name,
    h.Holiday_Date,
    COUNT(t.date_time) AS Hours_Available,
    ROUND(AVG(t.Temperature), 2) AS Avg_Temp_K,
    ROUND(AVG(t.Temperature) - 273.15, 2) AS Avg_Temp_C,
    ROUND(AVG(t.Traffic_Volume), 1) AS Avg_Traffic

FROM HolidayDates h

LEFT JOIN HourlyTraffic t
ON DATE(t.date_time) = h.Holiday_Date

GROUP BY h.Holiday_Name, h.Holiday_Date
ORDER BY h.Holiday_Name, h.Holiday_Date;

