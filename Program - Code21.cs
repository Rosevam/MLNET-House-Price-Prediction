using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

// ======================================================
// CODE 13 - LOAD TRAINING AND TESTING DATASETS
// ======================================================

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
    Console.WriteLine("Training or testing dataset not found!");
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

// Count records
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

Console.WriteLine("\nML.NET DATA LOADING");
Console.WriteLine("===================");

Console.WriteLine($"Training records: {trainingCount}");
Console.WriteLine($"Testing records: {testingCount}");

Console.WriteLine("\nBoth datasets loaded successfully!");


// Copy the house price into the Label column
// and prepare the categorical features
var preprocessingPipeline =
    mlContext.Transforms.CopyColumns(
        "Label",
        nameof(HouseData.Price)
    )

    // One-hot encode categorical features
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "SuburbEncoded",
            nameof(HouseData.Suburb)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "TypeEncoded",
            nameof(HouseData.Type)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "MethodEncoded",
            nameof(HouseData.Method)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "SellerGEncoded",
            nameof(HouseData.SellerG)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "CouncilAreaEncoded",
            nameof(HouseData.CouncilArea)
        )
    )
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            "RegionnameEncoded",
            nameof(HouseData.Regionname)
        )
    )

    // Combine numerical and encoded categorical features
    .Append(
        mlContext.Transforms.Concatenate(
            "Features",
            nameof(HouseData.Rooms),
            nameof(HouseData.Distance),
            nameof(HouseData.Postcode),
            nameof(HouseData.Bedroom2),
            nameof(HouseData.Bathroom),
            nameof(HouseData.Car),
            nameof(HouseData.Landsize),
            nameof(HouseData.BuildingArea),
            nameof(HouseData.YearBuilt),
            nameof(HouseData.Lattitude),
            nameof(HouseData.Longtitude),
            nameof(HouseData.Propertycount),
            "SuburbEncoded",
            "TypeEncoded",
            "MethodEncoded",
            "SellerGEncoded",
            "CouncilAreaEncoded",
            "RegionnameEncoded"
        )
    )

    // Normalize the feature vector
    .Append(
        mlContext.Transforms.NormalizeMeanVariance(
            "Features"
        )
    );

Console.WriteLine("\nML.NET PREPROCESSING");
Console.WriteLine("===================");

Console.WriteLine("Categorical features encoded.");
Console.WriteLine("Numerical and categorical features combined.");
Console.WriteLine("Preprocessing pipeline created successfully!");


// ======================================================
// CODE 21 - LIGHTGBM REGRESSION MODEL TRAINING
// ======================================================

Console.WriteLine("\nTRAINING LIGHTGBM REGRESSION MODEL");
Console.WriteLine("==================================");

// Configure the LightGBM regression trainer
var lightGbmTrainer =
    mlContext.Regression.Trainers.LightGbm(
        labelColumnName: "Label",
        featureColumnName: "Features",
        numberOfLeaves: 31,
        learningRate: 0.1,
        numberOfIterations: 300
    );

// Combine preprocessing and LightGBM
var lightGbmPipeline =
    preprocessingPipeline.Append(lightGbmTrainer);

// Train the model
ITransformer lightGbmModel;

try
{
    Console.WriteLine("\nStarting LightGBM training...");

    lightGbmModel = lightGbmPipeline.Fit(trainingData);

    Console.WriteLine("LightGBM model trained successfully!");
}
catch (Exception ex)
{
    Console.WriteLine("\nLIGHTGBM TRAINING ERROR");
    Console.WriteLine("=======================");
    Console.WriteLine(ex.ToString());
    return;
}

// Generate predictions using the testing dataset
var lightGbmPredictions =
    lightGbmModel.Transform(testingData);

// Display the first 10 predictions
Console.WriteLine("\nFIRST 10 LIGHTGBM PREDICTIONS");
Console.WriteLine("==============================");

var predictionRows = mlContext.Data
    .CreateEnumerable<HouseDataPrediction>(
        lightGbmPredictions,
        reuseRowObject: false
    )
    .Take(10);

foreach (var row in predictionRows)
{
    Console.WriteLine(
        $"Actual Price: {row.Label:N0} AUD | " +
        $"Predicted Price: {row.Score:N0} AUD"
    );
}

Console.WriteLine("\nLightGBM predictions generated successfully!");

// DATA CLASSES


public class HouseData
{
    [LoadColumn(0)]
    public string Suburb { get; set; } = "";

    // Column 1: Address excluded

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

    // Column 7: Date excluded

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


// Class used to display model predictions
public class HouseDataPrediction
{
    [ColumnName("Label")]
    public float Label { get; set; }

    [ColumnName("Score")]
    public float Score { get; set; }
}