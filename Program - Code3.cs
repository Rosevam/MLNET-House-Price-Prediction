using System;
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
    parser.TrimWhiteSpace = false;

    string[]? headers = parser.ReadFields();

    if (headers == null)
    {
        Console.WriteLine("Dataset is empty!");
        return;
    }

    int[] missingCounts = new int[headers.Length];

    int totalRecords = 0;
    int inconsistentRows = 0;

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values == null)
            continue;

        totalRecords++;

        if (values.Length != headers.Length)
            inconsistentRows++;

        for (int i = 0; i < headers.Length; i++)
        {
            if (i >= values.Length ||
                string.IsNullOrWhiteSpace(values[i]))
            {
                missingCounts[i]++;
            }
        }
    }

    Console.WriteLine("MISSING VALUES ANALYSIS");
    Console.WriteLine("=======================");

    Console.WriteLine($"Total records: {totalRecords}");
    Console.WriteLine($"Total columns: {headers.Length}");

    Console.WriteLine("\nMISSING VALUES PER COLUMN");
    Console.WriteLine("-------------------------");

    for (int i = 0; i < headers.Length; i++)
    {
        double percentage =
            (double)missingCounts[i] / totalRecords * 100;

        Console.WriteLine(
            $"{headers[i],-18} Missing: {missingCounts[i],6} ({percentage:F2}%)"
        );
    }

    Console.WriteLine("\nDATA QUALITY SUMMARY");
    Console.WriteLine("--------------------");

    Console.WriteLine($"Rows with inconsistent column counts: {inconsistentRows}");

    Console.WriteLine("\nAnalysis completed!");
}