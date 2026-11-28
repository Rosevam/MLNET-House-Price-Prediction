using System;
using System.IO;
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

// Dataset paths
string trainingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Training_Final.csv"
);

string testingPath = Path.Combine(
    dataFolder,
    "Melbourne_housing_Testing_Final.csv"
);

// Check dataset files
if (!File.Exists(trainingPath) || !File.Exists(testingPath))
{
    Console.WriteLine("Training or testing dataset not found!");
    return;
}

// Create ML.NET environment
MLContext mlContext = new MLContext(seed: 42);

// Load training data
IDataView trainingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        trainingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Load testing data
IDataView testingData =
    mlContext.Data.LoadFromTextFile<HouseData>(
        testingPath,
        hasHeader: true,
        separatorChar: ',',
        allowQuoting: true
    );

// Encode categorical features
var categoricalPipeline =
    mlContext.Transforms.Categorical.OneHotEncoding(
        "SuburbEncoded",
        nameof(HouseData.Suburb)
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
    );

// Combine numerical and categorical features
var featurePipeline =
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
    .Append(
        mlContext.Transforms.NormalizeMeanVariance(
            "Features"
        )
    );

// Define target variable and preprocessing pipeline
var preprocessingPipeline =
    mlContext.Transforms.CopyColumns(
        "Label",
        nameof(HouseData.Price)
    )
    .Append(categoricalPipeline)
    .Append(featurePipeline);

// Define SDCA regression model
var trainingPipeline =
    preprocessingPipeline.Append(
        mlContext.Regression.Trainers.Sdca(
            labelColumnName: "Label",
            featureColumnName: "Features"
        )
    );

// Train the model
Console.WriteLine("TRAINING SDCA MODEL");
Console.WriteLine("===================");

var trainedModel = trainingPipeline.Fit(trainingData);

Console.WriteLine("Model trained successfully!");

// Generate predictions using testing data
IDataView predictions =
    trainedModel.Transform(testingData);

// Evaluate model performance
var metrics = mlContext.Regression.Evaluate(
    predictions,
    labelColumnName: "Label",
    scoreColumnName: "Score"
);

// Display evaluation results
Console.WriteLine("\nSDCA MODEL EVALUATION");
Console.WriteLine("=====================");

Console.WriteLine(
    $"Mean Absolute Error (MAE): {metrics.MeanAbsoluteError:N2} AUD"
);

Console.WriteLine(
    $"Root Mean Squared Error (RMSE): {metrics.RootMeanSquaredError:N2} AUD"
);

Console.WriteLine(
    $"R-Squared (R²): {metrics.RSquared:F4}"
);

Console.WriteLine("\nModel evaluation completed!");

// Dataset structure matching the final 21-column CSV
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