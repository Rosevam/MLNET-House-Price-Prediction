using System;
using System.IO;

string filePath = Path.Combine(
    AppDomain.CurrentDomain.BaseDirectory,
    "Data",
    "Melbourne_housing_FULL.csv"
);

if (File.Exists(filePath))
{
    Console.WriteLine("Dataset found successfully!");

    string[] lines = File.ReadAllLines(filePath);

    Console.WriteLine($"Total rows: {lines.Length}");

    Console.WriteLine("\nFirst 5 lines of the dataset:");

    for (int i = 0; i < Math.Min(5, lines.Length); i++)
    {
        Console.WriteLine(lines[i]);
    }
}
else
{
    Console.WriteLine("Dataset not found!");
    Console.WriteLine(filePath);
}