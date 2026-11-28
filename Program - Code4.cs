using System;
using System.Collections.Generic;
using System.IO;
using Microsoft.VisualBasic.FileIO;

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

    string[] numericalColumns =
    {
        "Rooms",
        "Price",
        "Distance",
        "Bedroom2",
        "Bathroom",
        "Car",
        "Landsize",
        "BuildingArea",
        "YearBuilt",
        "Lattitude",
        "Longtitude",
        "Propertycount"
    };

    Dictionary<string, List<double>> numericalData = new();

    foreach (string column in numericalColumns)
    {
        numericalData[column] = new List<double>();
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
                    System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture,
                    out double number))
            {
                numericalData[columnName].Add(number);
            }
        }
    }

    Console.WriteLine("NUMERICAL FEATURE ANALYSIS");
    Console.WriteLine("=========================\n");

    foreach (var column in numericalData)
    {
        List<double> values = column.Value;

        if (values.Count == 0)
            continue;

        double minimum = double.MaxValue;
        double maximum = double.MinValue;
        double sum = 0;

        foreach (double value in values)
        {
            if (value < minimum)
                minimum = value;

            if (value > maximum)
                maximum = value;

            sum += value;
        }

        double average = sum / values.Count;

        Console.WriteLine($"Column: {column.Key}");
        Console.WriteLine($"Available values: {values.Count}");
        Console.WriteLine($"Minimum: {minimum:F2}");
        Console.WriteLine($"Maximum: {maximum:F2}");
        Console.WriteLine($"Average: {average:F2}");
        Console.WriteLine("-------------------------");
    }

    Console.WriteLine("\nNumerical analysis completed!");
}