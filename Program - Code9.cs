using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Globalization;
using Microsoft.VisualBasic.FileIO;

string inputPath = Path.GetFullPath(
    Path.Combine(
        AppDomain.CurrentDomain.BaseDirectory,
        "..", "..", "..",
        "Data",
        "Melbourne_housing_Imputed.csv"
    )
);

string outputPath = Path.Combine(
    Path.GetDirectoryName(inputPath)!,
    "Melbourne_housing_FinalCleaned.csv"
);

if (!File.Exists(inputPath))
{
    Console.WriteLine("Imputed dataset not found!");
    return;
}

string[] columnsToCorrect =
{
    "Bathroom",
    "BuildingArea",
    "YearBuilt"
};

Dictionary<string, List<double>> numericalData = new();

foreach (string column in columnsToCorrect)
{
    numericalData[column] = new List<double>();
}

// First pass: Collect valid values for median calculation

using (TextFieldParser parser = new TextFieldParser(inputPath))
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

    Dictionary<string, int> indexes = new();

    foreach (string column in columnsToCorrect)
    {
        indexes[column] = Array.IndexOf(headers, column);
    }

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        foreach (string column in columnsToCorrect)
        {
            int index = indexes[column];

            if (double.TryParse(
                values[index],
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out double number))
            {
                if (column == "YearBuilt")
                {
                    if (number >= 1800 && number <= 2026)
                        numericalData[column].Add(number);
                }
                else if (number > 0)
                {
                    numericalData[column].Add(number);
                }
            }
        }
    }
}

// Calculate medians

Dictionary<string, double> medians = new();

foreach (var column in numericalData)
{
    List<double> sortedValues = column.Value.OrderBy(x => x).ToList();

    if (sortedValues.Count == 0)
    {
        Console.WriteLine($"No valid values found for {column.Key}!");
        return;
    }

    int middle = sortedValues.Count / 2;

    double median = sortedValues.Count % 2 == 0
        ? (sortedValues[middle - 1] + sortedValues[middle]) / 2
        : sortedValues[middle];

    medians[column.Key] = median;
}

// Second pass: Replace invalid values

Dictionary<string, int> correctedCounts = new();

foreach (string column in columnsToCorrect)
{
    correctedCounts[column] = 0;
}

using (TextFieldParser parser = new TextFieldParser(inputPath))
using (StreamWriter writer = new StreamWriter(outputPath))
{
    parser.TextFieldType = FieldType.Delimited;
    parser.SetDelimiters(",");
    parser.HasFieldsEnclosedInQuotes = true;

    string[]? headers = parser.ReadFields();

    writer.WriteLine(string.Join(",", headers!.Select(EscapeCsv)));

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        for (int i = 0; i < headers.Length; i++)
        {
            string column = headers[i];

            if (!medians.ContainsKey(column))
                continue;

            bool valid = double.TryParse(
                values[i],
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out double number
            );

            bool invalidValue = !valid ||
                double.IsNaN(number) ||
                double.IsInfinity(number);

            if (column == "YearBuilt")
            {
                invalidValue = invalidValue ||
                    number < 1800 || number > 2026;
            }
            else
            {
                invalidValue = invalidValue || number <= 0;
            }

            if (invalidValue)
            {
                values[i] = medians[column].ToString(
                    "G",
                    CultureInfo.InvariantCulture
                );

                correctedCounts[column]++;
            }
        }

        writer.WriteLine(string.Join(",", values.Select(EscapeCsv)));
    }
}

// Display results

Console.WriteLine("INVALID DATA TREATMENT RESULTS");
Console.WriteLine("==============================");

foreach (var median in medians)
{
    Console.WriteLine($"{median.Key} median: {median.Value:F2}");
}

Console.WriteLine("\nCORRECTED VALUES");
Console.WriteLine("----------------");

foreach (var column in correctedCounts)
{
    Console.WriteLine($"{column.Key}: {column.Value}");
}

Console.WriteLine("\nTotal corrected values: " +
    correctedCounts.Values.Sum());

Console.WriteLine("\nFinal cleaned dataset saved!");
Console.WriteLine(outputPath);

Console.WriteLine("\nData treatment completed!");

static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}