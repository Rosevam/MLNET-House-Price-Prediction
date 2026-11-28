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
        "Melbourne_housing_Cleaned.csv"
    )
);

string outputPath = Path.Combine(
    Path.GetDirectoryName(inputPath)!,
    "Melbourne_housing_Imputed.csv"
);

string[] numericalColumns =
{
    "Bedroom2",
    "Bathroom",
    "Car",
    "Landsize",
    "BuildingArea",
    "YearBuilt",
    "Lattitude",
    "Longtitude"
};

if (!File.Exists(inputPath))
{
    Console.WriteLine("Cleaned dataset not found!");
    return;
}

string[] headers;

Dictionary<string, List<double>> numericalData = new();

foreach (string column in numericalColumns)
{
    numericalData[column] = new List<double>();
}

// First pass: Collect available numerical values

using (TextFieldParser parser = new TextFieldParser(inputPath))
{
    parser.TextFieldType = FieldType.Delimited;
    parser.SetDelimiters(",");
    parser.HasFieldsEnclosedInQuotes = true;

    headers = parser.ReadFields()!;

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        for (int i = 0; i < headers.Length; i++)
        {
            string column = headers[i];

            if (numericalData.ContainsKey(column) &&
                double.TryParse(
                    values[i],
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out double number))
            {
                numericalData[column].Add(number);
            }
        }
    }
}

// Calculate median for each column

Dictionary<string, double> medians = new();

foreach (var column in numericalData)
{
    List<double> sortedValues = column.Value.OrderBy(x => x).ToList();

    if (sortedValues.Count == 0)
    {
        Console.WriteLine($"No valid values found for {column.Key}.");
        return;
    }

    int middle = sortedValues.Count / 2;

    double median = sortedValues.Count % 2 == 0
        ? (sortedValues[middle - 1] + sortedValues[middle]) / 2
        : sortedValues[middle];

    medians[column.Key] = median;
}

// Second pass: Replace missing values

int replacedValues = 0;

using (TextFieldParser parser = new TextFieldParser(inputPath))
using (StreamWriter writer = new StreamWriter(outputPath))
{
    parser.TextFieldType = FieldType.Delimited;
    parser.SetDelimiters(",");
    parser.HasFieldsEnclosedInQuotes = true;

    string[]? columnHeaders = parser.ReadFields();

    writer.WriteLine(string.Join(",", columnHeaders!.Select(EscapeCsv)));

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        for (int i = 0; i < headers.Length; i++)
        {
            string column = headers[i];

            if (medians.ContainsKey(column))
            {
                bool validNumber = double.TryParse(
                    values[i],
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out double number
                ) && !double.IsNaN(number) && !double.IsInfinity(number);

                if (!validNumber)
                {
                    values[i] = medians[column].ToString(
                        "G",
                        CultureInfo.InvariantCulture
                    );

                    replacedValues++;
                }
            }
        }

        writer.WriteLine(string.Join(",", values.Select(EscapeCsv)));
    }
}

Console.WriteLine("MISSING VALUE IMPUTATION RESULTS");
Console.WriteLine("================================");

foreach (var median in medians)
{
    Console.WriteLine($"{median.Key}: Median = {median.Value:F2}");
}

Console.WriteLine($"\nTotal values replaced: {replacedValues}");
Console.WriteLine("\nImputed dataset saved successfully!");
Console.WriteLine(outputPath);

Console.WriteLine("\nImputation completed!");

static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}