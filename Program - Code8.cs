using System;
using System.IO;
using System.Globalization;
using System.Collections.Generic;
using Microsoft.VisualBasic.FileIO;

string inputPath = Path.GetFullPath(
    Path.Combine(
        AppDomain.CurrentDomain.BaseDirectory,
        "..", "..", "..",
        "Data",
        "Melbourne_housing_Imputed.csv"
    )
);

if (!File.Exists(inputPath))
{
    Console.WriteLine("Imputed dataset not found!");
    return;
}

string[] columnsToCheck =
{
    "Bedroom2",
    "Bathroom",
    "Car",
    "Landsize",
    "BuildingArea",
    "YearBuilt"
};

Dictionary<string, int> zeroCounts = new();

foreach (string column in columnsToCheck)
{
    zeroCounts[column] = 0;
}

int invalidYears = 0;
int totalRecords = 0;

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

    Dictionary<string, int> columnIndexes = new();

    foreach (string column in columnsToCheck)
    {
        columnIndexes[column] = Array.IndexOf(headers, column);
    }

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        totalRecords++;

        foreach (string column in columnsToCheck)
        {
            int index = columnIndexes[column];

            if (index >= 0 &&
                double.TryParse(
                    values[index],
                    NumberStyles.Float,
                    CultureInfo.InvariantCulture,
                    out double number) &&
                number == 0)
            {
                zeroCounts[column]++;
            }
        }

        int yearIndex = columnIndexes["YearBuilt"];

        if (yearIndex >= 0 &&
            int.TryParse(values[yearIndex], out int year) &&
            (year < 1800 || year > 2026))
        {
            invalidYears++;
        }
    }
}

Console.WriteLine("INVALID AND ZERO VALUES ANALYSIS");
Console.WriteLine("================================");

Console.WriteLine($"Total records: {totalRecords}");

Console.WriteLine("\nZERO VALUES PER COLUMN");
Console.WriteLine("----------------------");

foreach (var column in zeroCounts)
{
    Console.WriteLine($"{column.Key}: {column.Value}");
}

Console.WriteLine("\nINVALID CONSTRUCTION YEARS");
Console.WriteLine("--------------------------");

Console.WriteLine($"Years before 1800 or after 2026: {invalidYears}");

Console.WriteLine("\nAnalysis completed!");