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
            // Final Model Evaluation

            MLContext mlContext = new MLContext(seed: 42);

            // Define the corrected dataset folder
            string dataFolder = Path.GetFullPath(
                Path.Combine(
                    AppDomain.CurrentDomain.BaseDirectory,
                    "..", "..", "..",
                    "Data",
                    "Corrected_Data"));

            string trainingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Training_Final.csv");

            string testingPath = Path.Combine(
                dataFolder,
                "Melbourne_housing_Testing_Final.csv");

            // Load the final training dataset
            IDataView trainingData =
                mlContext.Data.LoadFromTextFile<HouseData>(
                    trainingPath,
                    hasHeader: true,
                    separatorChar: ',',
                    allowQuoting: true);

            // Load the separate testing dataset
            IDataView testingData =
                mlContext.Data.LoadFromTextFile<HouseData>(
                    testingPath,
                    hasHeader: true,
                    separatorChar: ',',
                    allowQuoting: true);

            Console.WriteLine("Final datasets loaded successfully.");
            Console.WriteLine(
                $"Training records: {trainingData.GetRowCount()}");

            Console.WriteLine(
                $"Testing records: {testingData.GetRowCount()}");

            var finalResults = new List<FinalModelResult>();

            // ==========================================
            // FINAL FASTTREE MODEL
            // ==========================================

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          FINAL FASTTREE EVALUATION");
            Console.WriteLine("==============================================");

            var fastTreePipeline =
                CreatePreprocessingPipeline(mlContext)
                .Append(
                    mlContext.Regression.Trainers.FastTree(
                        new Microsoft.ML.Trainers.FastTree
                            .FastTreeRegressionTrainer.Options
                        {
                            LabelColumnName = "Price",
                            FeatureColumnName = "Features",

                            NumberOfTrees = 300,
                            NumberOfLeaves = 20,
                            LearningRate = 0.1
                        }));

            // Train FastTree using the complete training dataset
            var fastTreeModel =
                fastTreePipeline.Fit(trainingData);

            // Generate predictions on the testing dataset
            IDataView fastTreePredictions =
                fastTreeModel.Transform(testingData);

            // Evaluate final FastTree performance
            var fastTreeMetrics =
                mlContext.Regression.Evaluate(
                    fastTreePredictions,
                    labelColumnName: "Price",
                    scoreColumnName: "Score");

            Console.WriteLine("FastTree final results:");
            Console.WriteLine(
                $"MAE:  {fastTreeMetrics.MeanAbsoluteError:N2} AUD");

            Console.WriteLine(
                $"RMSE: {fastTreeMetrics.RootMeanSquaredError:N2} AUD");

            Console.WriteLine(
                $"R²:   {fastTreeMetrics.RSquared:F4}");

            finalResults.Add(new FinalModelResult
            {
                ModelName = "FastTree",
                MAE = fastTreeMetrics.MeanAbsoluteError,
                RMSE = fastTreeMetrics.RootMeanSquaredError,
                R2 = fastTreeMetrics.RSquared
            });

            // ==========================================
            // FINAL LIGHTGBM MODEL
            // ==========================================

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          FINAL LIGHTGBM EVALUATION");
            Console.WriteLine("==============================================");

            var lightGbmPipeline =
                CreatePreprocessingPipeline(mlContext)
                .Append(
                    mlContext.Regression.Trainers.LightGbm(
                        new Microsoft.ML.Trainers.LightGbm
                            .LightGbmRegressionTrainer.Options
                        {
                            LabelColumnName = "Price",
                            FeatureColumnName = "Features",

                            NumberOfIterations = 200,
                            NumberOfLeaves = 31,
                            LearningRate = 0.1
                        }));

            // Train LightGBM using the complete training dataset
            var lightGbmModel =
                lightGbmPipeline.Fit(trainingData);

            // Generate predictions on the testing dataset
            IDataView lightGbmPredictions =
                lightGbmModel.Transform(testingData);

            // Evaluate final LightGBM performance
            var lightGbmMetrics =
                mlContext.Regression.Evaluate(
                    lightGbmPredictions,
                    labelColumnName: "Price",
                    scoreColumnName: "Score");

            Console.WriteLine("LightGBM final results:");
            Console.WriteLine(
                $"MAE:  {lightGbmMetrics.MeanAbsoluteError:N2} AUD");

            Console.WriteLine(
                $"RMSE: {lightGbmMetrics.RootMeanSquaredError:N2} AUD");

            Console.WriteLine(
                $"R²:   {lightGbmMetrics.RSquared:F4}");

            finalResults.Add(new FinalModelResult
            {
                ModelName = "LightGBM",
                MAE = lightGbmMetrics.MeanAbsoluteError,
                RMSE = lightGbmMetrics.RootMeanSquaredError,
                R2 = lightGbmMetrics.RSquared
            });

            // ==========================================
            // FINAL MODEL COMPARISON
            // ==========================================

            Console.WriteLine();
            Console.WriteLine("==============================================");
            Console.WriteLine("          FINAL MODEL COMPARISON");
            Console.WriteLine("==============================================");

            Console.WriteLine(
                "{0,-15} {1,15} {2,15} {3,10}",
                "Model",
                "MAE (AUD)",
                "RMSE (AUD)",
                "R²");

            Console.WriteLine(
                "--------------------------------------------------------------");

            foreach (var result in finalResults)
            {
                Console.WriteLine(
                    "{0,-15} {1,15:N2} {2,15:N2} {3,10:F4}",
                    result.ModelName,
                    result.MAE,
                    result.RMSE,
                    result.R2);
            }

            Console.WriteLine(
                "--------------------------------------------------------------");

            // Identify the best final model based on R²
            var bestModel = finalResults
                .OrderByDescending(result => result.R2)
                .First();

            Console.WriteLine();
            Console.WriteLine("Best Final Model:");
            Console.WriteLine(bestModel.ModelName);

            Console.WriteLine(
                $"R²: {bestModel.R2:F4}");

            Console.WriteLine(
                $"MAE: {bestModel.MAE:N2} AUD");

            Console.WriteLine(
                $"RMSE: {bestModel.RMSE:N2} AUD");

            // ==========================================
            // SAVE FINAL LIGHTGBM MODEL
            // ==========================================

            string modelPath = Path.Combine(
                dataFolder,
                "LightGBM_FinalModel.zip");

            mlContext.Model.Save(
                lightGbmModel,
                trainingData.Schema,
                modelPath);

            Console.WriteLine();
            Console.WriteLine("Final LightGBM model saved.");
            Console.WriteLine(modelPath);

            Console.WriteLine();
            Console.WriteLine("Final model evaluation completed.");

            Console.ReadLine();
        }

        // ==========================================
        // PREPROCESSING PIPELINE
        // ==========================================

        static IEstimator<ITransformer>
            CreatePreprocessingPipeline(MLContext mlContext)
        {
            var pipeline =
                mlContext.Transforms.Categorical.OneHotEncoding(
                    "SuburbEncoded", "Suburb")

                .Append(
                    mlContext.Transforms.Categorical.OneHotEncoding(
                        "TypeEncoded", "Type"))

                .Append(
                    mlContext.Transforms.Categorical.OneHotEncoding(
                        "MethodEncoded", "Method"))

                .Append(
                    mlContext.Transforms.Categorical.OneHotEncoding(
                        "SellerGEncoded", "SellerG"))

                .Append(
                    mlContext.Transforms.Categorical.OneHotEncoding(
                        "CouncilAreaEncoded", "CouncilArea"))

                .Append(
                    mlContext.Transforms.Categorical.OneHotEncoding(
                        "RegionnameEncoded", "Regionname"))

                .Append(
                    mlContext.Transforms.ReplaceMissingValues(
                        "Propertycount", "Propertycount"))

                .Append(
                    mlContext.Transforms.Concatenate(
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

    // ==========================================
    // FINAL MODEL RESULT CLASS
    // ==========================================

    public class FinalModelResult
    {
        public string ModelName { get; set; } = string.Empty;

        public double MAE { get; set; }

        public double RMSE { get; set; }

        public double R2 { get; set; }
    }
}