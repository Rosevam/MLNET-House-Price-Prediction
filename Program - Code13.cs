using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

// Locate the Corrected_Data folder
string dataFolder = Path.GetFullPath(
    Path.Combine(
        AppDomain.CurrentDomain.BaseDirectory,
        "..", "..", "..",
        "Data",
        "Corrected_Data"
    )
);

// Define final dataset paths
string trainingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Training_Final.csv"
);

string testingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Testing_Final.csv"
);

// Check whether both files exist
Console.WriteLine("DATASET FILE LOCATION CHECK");
Console.WriteLine("===========================");

Console.WriteLine($"Data folder: {dataFolder}");

Console.WriteLine($"Training file exists: {File.Exists(trainingPath)}");
Console.WriteLine($"Testing file exists: {File.Exists(testingPath)}");

if (!File.Exists(trainingPath) || !File.Exists(testingPath))
{
    Console.WriteLine("\nTraining or testing dataset not found!");
    return;
}

// Create ML.NET environment
MLContext mlContext = new MLContext(seed: 42);

// Load training dataset
IDataView trainingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        trainingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Load testing dataset
IDataView testingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        testingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Count records in both datasets
int trainingCount = mlContext.Data
    .CreateEnumerable<HouseData>(
        trainingData,
        reuseRowObject: false
    )
    .Count();

int testingCount = mlContext.Data
    .CreateEnumerable<HouseData>(
        testingData,
        reuseRowObject: false
    )
    .Count();

// Display results
Console.WriteLine("\nML.NET DATA LOADING");
Console.WriteLine("===================");

Console.WriteLine($"Training records: {trainingCount}");
Console.WriteLine($"Testing records: {testingCount}");

Console.WriteLine("\nFirst 5 training records:");

var preview = mlContext.Data
    .CreateEnumerable<HouseData>(
        trainingData,
        reuseRowObject: false
    )
    .Take(5);

foreach (var record in preview)
{
    Console.WriteLine(
        $"Suburb: {record.Suburb}, " +
        $"Rooms: {record.Rooms}, " +
        $"Building Area: {record.BuildingArea}, " +
        $"Price: {record.Price}"
    );
}

Console.WriteLine("\nBoth datasets loaded successfully!");

// Define the structure of the dataset
public class HouseData
{
    [LoadColumn(0)]
    public string Suburb { get; set; } = "";

    // Column 1: Address (excluded)

    [LoadColumn(2)]
    public float Rooms { get; set; }

    [LoadColumn(3)]
    public string Type { get; set; } = "";

    [LoadColumn(4)]
    public float Price { get; set; }

    [LoadColumn(5)]
    public string Method { get; set; } = "";

    [LoadColumn(6)]
    public string SellerG { get; set; } = "";

    // Column 7: Date (excluded)

    [LoadColumn(8)]
    public float Distance { get; set; }

    [LoadColumn(9)]
    public float Postcode { get; set; }

    [LoadColumn(10)]
    public float Bedroom2 { get; set; }

    [LoadColumn(11)]
    public float Bathroom { get; set; }

    [LoadColumn(12)]
    public float Car { get; set; }

    [LoadColumn(13)]
    public float Landsize { get; set; }

    [LoadColumn(14)]
    public float BuildingArea { get; set; }

    [LoadColumn(15)]
    public float YearBuilt { get; set; }

    [LoadColumn(16)]
    public string CouncilArea { get; set; } = "";

    [LoadColumn(17)]
    public float Lattitude { get; set; }

    [LoadColumn(18)]
    public float Longtitude { get; set; }

    [LoadColumn(19)]
    public string Regionname { get; set; } = "";

    [LoadColumn(20)]
    public float Propertycount { get; set; }
}