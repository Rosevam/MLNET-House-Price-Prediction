using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Microsoft.VisualBasic.FileIO;

string inputPath = Path.GetFullPath(
    Path.Combine(
        AppDomain.CurrentDomain.BaseDirectory,
        "..", "..", "..",
        "Data",
        "Melbourne_housing_FinalCleaned.csv"
    )
);

string outputPath = Path.Combine(
    Path.GetDirectoryName(inputPath)!,
    "Melbourne_housing_CategoricalProcessed.csv"
);

if (!File.Exists(inputPath))
{
    Console.WriteLine("Final cleaned dataset not found!");
    return;
}

// Categorical columns selected for preparation
string[] categoricalColumns =
{
    "Suburb",
    "Type",
    "Method",
    "SellerG",
    "CouncilArea",
    "Regionname"
};

int totalRecords = 0;
int correctedValues = 0;

using (TextFieldParser parser = new TextFieldParser(inputPath))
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

    Dictionary<string, int> columnIndexes = new();

    foreach (string column in categoricalColumns)
    {
        int index = Array.IndexOf(headers, column);

        if (index == -1)
        {
            Console.WriteLine($"Column {column} not found!");
            return;
        }

        columnIndexes[column] = index;
    }

    // Write original column headers
    writer.WriteLine(string.Join(",", headers.Select(EscapeCsv)));

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        totalRecords++;

        foreach (string column in categoricalColumns)
        {
            int index = columnIndexes[column];

            string originalValue = values[index];

            string cleanedValue = originalValue.Trim();

            if (originalValue != cleanedValue)
            {
                correctedValues++;
            }

            values[index] = cleanedValue;
        }

        writer.WriteLine(
            string.Join(",", values.Select(EscapeCsv))
        );
    }
}

Console.WriteLine("CATEGORICAL FEATURE PROCESSING");
Console.WriteLine("==============================");

Console.WriteLine($"Total records processed: {totalRecords}");
Console.WriteLine($"Categorical columns processed: {categoricalColumns.Length}");
Console.WriteLine($"Values with extra spaces corrected: {correctedValues}");

Console.WriteLine("\nProcessed dataset saved successfully!");
Console.WriteLine(outputPath);

Console.WriteLine("\nCategorical processing completed!");

static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}