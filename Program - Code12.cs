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
        "Melbourne_housing_FeatureSelected.csv"
    )
);

string dataFolder = Path.GetDirectoryName(inputPath)!;

string trainingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Training.csv"
);

string testingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Testing.csv"
);

if (!File.Exists(inputPath))
{
    Console.WriteLine("Feature-selected dataset not found!");
    return;
}

string[]? headers;
List<string[]> records = new();

using (TextFieldParser parser = new TextFieldParser(inputPath))
{
    parser.TextFieldType = FieldType.Delimited;
    parser.SetDelimiters(",");
    parser.HasFieldsEnclosedInQuotes = true;

    headers = parser.ReadFields();

    if (headers == null)
    {
        Console.WriteLine("Dataset is empty!");
        return;
    }

    while (!parser.EndOfData)
    {
        string[]? values = parser.ReadFields();

        if (values != null && values.Length == headers.Length)
        {
            records.Add(values);
        }
    }
}

// Shuffle records using a fixed random seed
Random random = new Random(42);

for (int i = records.Count - 1; i > 0; i--)
{
    int j = random.Next(i + 1);

    (records[i], records[j]) = (records[j], records[i]);
}

// Split the dataset: 80% training and 20% testing
int trainingCount = (int)(records.Count * 0.80);

List<string[]> trainingRecords = records
    .Take(trainingCount)
    .ToList();

List<string[]> testingRecords = records
    .Skip(trainingCount)
    .ToList();

// Save training dataset
WriteDataset(trainingPath, headers, trainingRecords);

// Save testing dataset
WriteDataset(testingPath, headers, testingRecords);

Console.WriteLine("DATASET SPLITTING");
Console.WriteLine("=================");

Console.WriteLine($"Total records: {records.Count}");
Console.WriteLine($"Training records: {trainingRecords.Count}");
Console.WriteLine($"Testing records: {testingRecords.Count}");

Console.WriteLine("\nTraining dataset saved:");
Console.WriteLine(trainingPath);

Console.WriteLine("\nTesting dataset saved:");
Console.WriteLine(testingPath);

Console.WriteLine("\nDataset splitting completed!");

static void WriteDataset(
    string path,
    string[] headers,
    List<string[]> records)
{
    using StreamWriter writer = new StreamWriter(path);

    writer.WriteLine(string.Join(",", headers.Select(EscapeCsv)));

    foreach (string[] record in records)
    {
        writer.WriteLine(string.Join(",", record.Select(EscapeCsv)));
    }
}

static string EscapeCsv(string value)
{
    return "\"" + value.Replace("\"", "\"\"") + "\"";
}