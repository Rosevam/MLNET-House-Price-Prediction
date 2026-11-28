using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HousePricePrediction
{
    internal class Program
    {
        static void Main(string[] args)
        {
            // Hyperparameter Tuning

            MLContext mlContext = new MLContext(seed: 42);

            // Load the corrected training dataset
            string dataFolder = Path.GetFullPath(
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "..", "..", "..",
                    "Data",
                    "Corrected_Data"));

            string trainingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Training_Final.csv");

            IDataView data = mlContext.Data.LoadFromTextFile<HouseData>(
                trainingPath,
                hasHeader: true,
                separatorChar: ',',
                allowQuoting: true);

            Console.WriteLine("Corrected training dataset loaded.");

            // Split the training dataset into training and validation data
            var split = mlContext.Data.TrainTestSplit(
                data,
                testFraction: 0.20,
                seed: 42);

            IDataView trainingData = split.TrainSet;
            IDataView validationData = split.TestSet;

            Console.WriteLine();
            Console.WriteLine("Training and validation split completed.");
            Console.WriteLine($"Training records: {trainingData.GetRowCount()}");
            Console.WriteLine($"Validation records: {validationData.GetRowCount()}");

            // Define FastTree configurations
            var fastTreeConfigurations = new List<FastTreeConfiguration>
            {
                new FastTreeConfiguration
                {
                    NumberOfTrees = 100,
                    NumberOfLeaves = 10,
                    LearningRate = 0.05
                },

                new FastTreeConfiguration
                {
                    NumberOfTrees = 200,
                    NumberOfLeaves = 20,
                    LearningRate = 0.10
                },

                new FastTreeConfiguration
                {
                    NumberOfTrees = 300,
                    NumberOfLeaves = 20,
                    LearningRate = 0.10
                }
            };

            // Define LightGBM configurations
            var lightGbmConfigurations = new List<LightGbmConfiguration>
            {
                new LightGbmConfiguration
                {
                    NumberOfIterations = 100,
                    NumberOfLeaves = 15,
                    LearningRate = 0.05
                },

                new LightGbmConfiguration
                {
                    NumberOfIterations = 200,
                    NumberOfLeaves = 31,
                    LearningRate = 0.10
                },

                new LightGbmConfiguration
                {
                    NumberOfIterations = 300,
                    NumberOfLeaves = 31,
                    LearningRate = 0.10
                }
            };

            var results = new List<TuningResult>();

            // Hyperparameter tuning for FastTree
            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          FASTTREE HYPERPARAMETER TUNING");
            Console.WriteLine("==============================================");

            foreach (var configuration in fastTreeConfigurations)
            {
                Console.WriteLine();
                Console.WriteLine(
                    $"Trees: {configuration.NumberOfTrees}, " +
                    $"Leaves: {configuration.NumberOfLeaves}, " +
                    $"Learning Rate: {configuration.LearningRate}");

                var pipeline = CreatePreprocessingPipeline(mlContext)
                    .Append(
                        mlContext.Regression.Trainers.FastTree(
                            new Microsoft.ML.Trainers.FastTree.FastTreeRegressionTrainer.Options
                            {
                                LabelColumnName = "Price",
                                FeatureColumnName = "Features",
                                NumberOfTrees = configuration.NumberOfTrees,
                                NumberOfLeaves = configuration.NumberOfLeaves,
                                LearningRate = configuration.LearningRate
                            }));

                var model = pipeline.Fit(trainingData);

                IDataView predictions = model.Transform(validationData);

                var metrics = mlContext.Regression.Evaluate(
                    predictions,
                    labelColumnName: "Price",
                    scoreColumnName: "Score");

                Console.WriteLine($"MAE:  {metrics.MeanAbsoluteError:N2} AUD");
                Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError:N2} AUD");
                Console.WriteLine($"R²:   {metrics.RSquared:F4}");

                results.Add(new TuningResult
                {
                    ModelName = "FastTree",
                    Configuration = configuration.ToString(),
                    MAE = metrics.MeanAbsoluteError,
                    RMSE = metrics.RootMeanSquaredError,
                    R2 = metrics.RSquared
                });
            }

            // Hyperparameter tuning for LightGBM
            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("         LIGHTGBM HYPERPARAMETER TUNING");
            Console.WriteLine("==============================================");

            foreach (var configuration in lightGbmConfigurations)
            {
                Console.WriteLine();
                Console.WriteLine(
                    $"Iterations: {configuration.NumberOfIterations}, " +
                    $"Leaves: {configuration.NumberOfLeaves}, " +
                    $"Learning Rate: {configuration.LearningRate}");

                var pipeline = CreatePreprocessingPipeline(mlContext)
                    .Append(
                        mlContext.Regression.Trainers.LightGbm(
                            new Microsoft.ML.Trainers.LightGbm.LightGbmRegressionTrainer.Options
                            {
                                LabelColumnName = "Price",
                                FeatureColumnName = "Features",
                                NumberOfIterations = configuration.NumberOfIterations,
                                NumberOfLeaves = configuration.NumberOfLeaves,
                                LearningRate = configuration.LearningRate
                            }));

                var model = pipeline.Fit(trainingData);

                IDataView predictions = model.Transform(validationData);

                var metrics = mlContext.Regression.Evaluate(
                    predictions,
                    labelColumnName: "Price",
                    scoreColumnName: "Score");

                Console.WriteLine($"MAE:  {metrics.MeanAbsoluteError:N2} AUD");
                Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError:N2} AUD");
                Console.WriteLine($"R²:   {metrics.RSquared:F4}");

                results.Add(new TuningResult
                {
                    ModelName = "LightGBM",
                    Configuration = configuration.ToString(),
                    MAE = metrics.MeanAbsoluteError,
                    RMSE = metrics.RootMeanSquaredError,
                    R2 = metrics.RSquared
                });
            }

            // Display the best configuration for each model
            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          BEST CONFIGURATIONS");
            Console.WriteLine("==============================================");

            foreach (string modelName in new[] { "FastTree", "LightGBM" })
            {
                var bestResult = results
                    .Where(result => result.ModelName == modelName)
                    .OrderByDescending(result => result.R2)
                    .First();

                Console.WriteLine();
                Console.WriteLine($"Best {modelName} configuration:");
                Console.WriteLine(bestResult.Configuration);
                Console.WriteLine($"MAE:  {bestResult.MAE:N2} AUD");
                Console.WriteLine($"RMSE: {bestResult.RMSE:N2} AUD");
                Console.WriteLine($"R²:   {bestResult.R2:F4}");
            }

            Console.WriteLine();
            Console.WriteLine("Hyperparameter tuning completed.");

            Console.ReadLine();
        }

        // Create the preprocessing pipeline
        static IEstimator<ITransformer> CreatePreprocessingPipeline(
            MLContext mlContext)
        {
            var pipeline = mlContext.Transforms.Categorical.OneHotEncoding(
                    "SuburbEncoded", "Suburb")
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    "TypeEncoded", "Type"))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    "MethodEncoded", "Method"))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    "SellerGEncoded", "SellerG"))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    "CouncilAreaEncoded", "CouncilArea"))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    "RegionnameEncoded", "Regionname"))
                .Append(mlContext.Transforms.ReplaceMissingValues(
                    "Propertycount", "Propertycount"))
                .Append(mlContext.Transforms.Concatenate(
                    "Features",
                    "Rooms",
                    "Distance",
                    "Postcode",
                    "Bedroom2",
                    "Bathroom",
                    "Car",
                    "Landsize",
                    "BuildingArea",
                    "YearBuilt",
                    "Lattitude",
                    "Longtitude",
                    "Propertycount",
                    "SuburbEncoded",
                    "TypeEncoded",
                    "MethodEncoded",
                    "SellerGEncoded",
                    "CouncilAreaEncoded",
                    "RegionnameEncoded"));

            return pipeline;
        }
    }

    // Dataset class using the original 21-column CSV structure
    public class HouseData
    {
        [LoadColumn(0)]
        public string Suburb { get; set; } = string.Empty;

        [LoadColumn(1)]
        public string Address { get; set; } = string.Empty;

        [LoadColumn(2)]
        public float Rooms { get; set; }

        [LoadColumn(3)]
        public string Type { get; set; } = string.Empty;

        [LoadColumn(4)]
        public float Price { get; set; }

        [LoadColumn(5)]
        public string Method { get; set; } = string.Empty;

        [LoadColumn(6)]
        public string SellerG { get; set; } = string.Empty;

        [LoadColumn(7)]
        public string Date { get; set; } = string.Empty;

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
        public string CouncilArea { get; set; } = string.Empty;

        [LoadColumn(17)]
        public float Lattitude { get; set; }

        [LoadColumn(18)]
        public float Longtitude { get; set; }

        [LoadColumn(19)]
        public string Regionname { get; set; } = string.Empty;

        [LoadColumn(20)]
        public float Propertycount { get; set; }
    }

    public class FastTreeConfiguration
    {
        public int NumberOfTrees { get; set; }

        public int NumberOfLeaves { get; set; }

        public double LearningRate { get; set; }

        public override string ToString()
        {
            return $"Trees = {NumberOfTrees}, " +
                   $"Leaves = {NumberOfLeaves}, " +
                   $"Learning Rate = {LearningRate}";
        }
    }

    public class LightGbmConfiguration
    {
        public int NumberOfIterations { get; set; }

        public int NumberOfLeaves { get; set; }

        public double LearningRate { get; set; }

        public override string ToString()
        {
            return $"Iterations = {NumberOfIterations}, " +
                   $"Leaves = {NumberOfLeaves}, " +
                   $"Learning Rate = {LearningRate}";
        }
    }

    public class TuningResult
    {
        public string ModelName { get; set; } = string.Empty;

        public string Configuration { get; set; } = string.Empty;

        public double MAE { get; set; }

        public double RMSE { get; set; }

        public double R2 { get; set; }
    }
}