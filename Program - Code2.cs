using System;
using System.IO;

string filePath = Path.Combine(
    AppDomain.CurrentDomain.BaseDirectory,
    "Data",
    "Melbourne_housing_FULL.csv"
);

string[] lines = File.ReadAllLines(filePath);

string[] headers = lines[0].Split(',');

Console.WriteLine("DATASET EXPLORATION");
Console.WriteLine("===================");

Console.WriteLine($"Total records: {lines.Length - 1}");
Console.WriteLine($"Total columns: {headers.Length}");

Console.WriteLine("\nDATASET COLUMNS");
Console.WriteLine("---------------");

foreach (string header in headers)
{
    Console.WriteLine(header);
}

// Investigate missing prices

int priceIndex = Array.IndexOf(headers, "Price");

int missingPrices = 0;
int availablePrices = 0;

for (int i = 1; i < lines.Length; i++)
{
    string[] values = lines[i].Split(',');

    if (string.IsNullOrWhiteSpace(values[priceIndex]))
    {
        missingPrices++;
    }
    else
    {
        availablePrices++;
    }
}

Console.WriteLine("\nPRICE ANALYSIS");
Console.WriteLine("--------------");

Console.WriteLine($"Available prices: {availablePrices}");
Console.WriteLine($"Missing prices: {missingPrices}");

Console.WriteLine("\nExploration completed!");