# Load package
library(neuralnet)

# 1. Load dataset (place CSV inside data/)
data <- read.csv("data/Student_Performance.csv")

# 2. Prepare target and scale numeric predictors
data$Pass <- as.numeric(data$Pass)
predictors <- c("MathScore", "ReadingScore", "WritingScore", "StudyHours")

# Keep complete cases
data <- data[complete.cases(data[, c("Pass", predictors)]), ]

# Standardize predictors
data[, predictors] <- scale(data[, predictors])

# 3. Train/test split (70% train, 30% test)
set.seed(123)
train_idx <- sample(seq_len(nrow(data)), size = 0.7 * nrow(data))
train_df <- data[train_idx, ]
test_df  <- data[-train_idx, ]

# 4. Fit neural network (1 hidden layer with 3 neurons)
nn_model <- neuralnet(
  Pass ~ MathScore + ReadingScore + WritingScore + StudyHours,
  data = train_df,
  hidden = 3,
  linear.output = FALSE
)

# Save network plot
dir.create("outputs", showWarnings = FALSE)
png("outputs/neural_network_plot.png", width = 900, height = 650)
plot(nn_model)
dev.off()

# 5. Predict on test set using a 0.5 probability cutoff
pred <- compute(nn_model, test_df[, predictors])
pred_class <- ifelse(pred$net.result > 0.5, 1, 0)

conf_matrix <- table(Predicted = pred_class, Actual = test_df$Pass)
print(conf_matrix)

accuracy <- mean(pred_class == test_df$Pass)
cat("Test Accuracy:", round(accuracy * 100, 2), "%\n")
