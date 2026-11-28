using System;
using System.IO;
using System.Linq;
using System.Globalization;
using Microsoft.VisualBasic.FileIO;

string filePath = Path.Combine(
    AppDomain.CurrentDomain.BaseDirectory,
    "Data",
    "Melbourne_housing_FULL.csv"
);

string outputPath = Path.Combine(
    AppDomain.CurrentDomain.BaseDirectory,
    "..",
    "..",
    "..",
    "Data",
    "Melbourne_housing_Cleaned.csv"
);

outputPath = Path.GetFullPath(outputPath);

if (!File.Exists(filePath))
{
    Console.WriteLine("Original dataset not found!");
    return;
}

int totalRecords = 0;
int retainedRecords = 0;
int removedRecords = 0;

using (TextFieldParser parser = new TextFieldParser(filePath))
using (StreamWriter writer = new StreamWriter(outputPath))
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

    int priceIndex = Array.IndexOf(headers, "Price");

    if (priceIndex == -1)
    {
        Console.WriteLine("Price column not found!");
        return;
    }

    // Write the original column names
    writer.WriteLine(string.Join(",", headers.Select(EscapeCsv)));

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null)
            continue;

        totalRecords++;

        if (values.Length != headers.Length)
        {
            removedRecords++;
            continue;
        }

        bool validPrice =
            !string.IsNullOrWhiteSpace(values[priceIndex]) &&
            double.TryParse(
                values[priceIndex],
                NumberStyles.Float,
                CultureInfo.InvariantCulture,
                out double price
            ) &&
            !double.IsNaN(price) &&
            !double.IsInfinity(price);

        if (validPrice)
        {
            writer.WriteLine(
                string.Join(",", values.Select(EscapeCsv))
            );

            retainedRecords++;
        }
        else
        {
            removedRecords++;
        }
    }
}

Console.WriteLine("DATASET CLEANING RESULTS");
Console.WriteLine("========================");

Console.WriteLine($"Original records: {totalRecords}");
Console.WriteLine($"Retained records: {retainedRecords}");
Console.WriteLine($"Removed records: {removedRecords}");

Console.WriteLine("\nCleaned dataset saved successfully!");
Console.WriteLine(outputPath);

Console.WriteLine("\nCleaning completed!");

// CSV formatting method
static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}