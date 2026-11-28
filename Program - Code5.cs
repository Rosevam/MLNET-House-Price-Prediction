using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.VisualBasic.FileIO;
using System.Globalization;

string filePath = Path.Combine(
    AppDomain.CurrentDomain.BaseDirectory,
    "Data",
    "Melbourne_housing_FULL.csv"
);

if (!File.Exists(filePath))
{
    Console.WriteLine("Dataset not found!");
    return;
}

string[] numericalColumns =
{
    "Price",
    "Landsize",
    "BuildingArea",
    "YearBuilt"
};

Dictionary<string, List<double>> numericalData = new();

foreach (string column in numericalColumns)
{
    numericalData[column] = new List<double>();
}

using (TextFieldParser parser = new TextFieldParser(filePath))
{
    parser.TextFieldType = FieldType.Delimited;
    parser.SetDelimiters(",");
    parser.HasFieldsEnclosedInQuotes = true;

    string[]? headers = parser.ReadFields();

    if (headers == null)
    {
        Console.WriteLine("Dataset is empty!");
        return;
    }

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        for (int i = 0; i < headers.Length; i++)
        {
            string columnName = headers[i];

            if (numericalData.ContainsKey(columnName) &&
                double.TryParse(
                    values[i],
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out double number))
            {
                numericalData[columnName].Add(number);
            }
        }
    }
}

Console.WriteLine("OUTLIER INVESTIGATION");
Console.WriteLine("=====================\n");

foreach (var column in numericalData)
{
    List<double> values = column.Value
        .Where(x => !double.IsNaN(x) && !double.IsInfinity(x))
        .OrderBy(x => x)
        .ToList();

    if (values.Count < 4)
        continue;

    double q1 = CalculatePercentile(values, 0.25);
    double q3 = CalculatePercentile(values, 0.75);

    double iqr = q3 - q1;

    double lowerBound = q1 - 1.5 * iqr;
    double upperBound = q3 + 1.5 * iqr;

    int outlierCount = values.Count(
        x => x < lowerBound || x > upperBound
    );

    double percentage =
        (double)outlierCount / values.Count * 100;

    Console.WriteLine($"Column: {column.Key}");
    Console.WriteLine($"Available values: {values.Count}");
    Console.WriteLine($"Q1: {q1:F2}");
    Console.WriteLine($"Q3: {q3:F2}");
    Console.WriteLine($"IQR: {iqr:F2}");
    Console.WriteLine($"Lower boundary: {lowerBound:F2}");
    Console.WriteLine($"Upper boundary: {upperBound:F2}");
    Console.WriteLine($"Potential outliers: {outlierCount}");
    Console.WriteLine($"Outlier percentage: {percentage:F2}%");
    Console.WriteLine("-----------------------------");
}

Console.WriteLine("\nOutlier investigation completed!");

static double CalculatePercentile(List<double> sortedValues, double percentile)
{
    double position = (sortedValues.Count - 1) * percentile;

    int lowerIndex = (int)Math.Floor(position);
    int upperIndex = (int)Math.Ceiling(position);

    if (lowerIndex == upperIndex)
        return sortedValues[lowerIndex];

    double fraction = position - lowerIndex;

    return sortedValues[lowerIndex] +
           fraction * (sortedValues[upperIndex] - sortedValues[lowerIndex]);
}