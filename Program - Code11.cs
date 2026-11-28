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
        "Melbourne_housing_CategoricalProcessed.csv"
    )
);

string outputPath = Path.Combine(
    Path.GetDirectoryName(inputPath)!,
    "Melbourne_housing_FeatureSelected.csv"
);

// Columns selected for the prediction model
string[] selectedColumns =
{
    "Suburb",
    "Rooms",
    "Type",
    "Method",
    "SellerG",
    "Distance",
    "Postcode",
    "Bedroom2",
    "Bathroom",
    "Car",
    "Landsize",
    "BuildingArea",
    "YearBuilt",
    "CouncilArea",
    "Lattitude",
    "Longtitude",
    "Regionname",
    "Propertycount",
    "Price"
};

if (!File.Exists(inputPath))
{
    Console.WriteLine("Processed dataset not found!");
    return;
}

int totalRecords = 0;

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

    List<int> selectedIndexes = new();

    foreach (string column in selectedColumns)
    {
        int index = Array.IndexOf(headers, column);

        if (index == -1)
        {
            Console.WriteLine($"Column {column} not found!");
            return;
        }

        selectedIndexes.Add(index);
    }

    writer.WriteLine(string.Join(",", selectedColumns.Select(EscapeCsv)));

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null || values.Length != headers.Length)
            continue;

        string[] selectedValues = selectedIndexes
            .Select(index => values[index])
            .ToArray();

        writer.WriteLine(string.Join(",", selectedValues.Select(EscapeCsv)));

        totalRecords++;
    }
}

Console.WriteLine("FEATURE SELECTION");
Console.WriteLine("=================");

Console.WriteLine($"Records processed: {totalRecords}");
Console.WriteLine($"Original columns: 21");
Console.WriteLine($"Selected columns: {selectedColumns.Length}");
Console.WriteLine($"Excluded columns: Address, Date");

Console.WriteLine("\nFeature-selected dataset saved successfully!");
Console.WriteLine(outputPath);

static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}