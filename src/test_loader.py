from data_loader import create_datasets

train_ds, val_ds, test_ds, class_names = create_datasets()

print("Classes:", class_names)
print("Train batches:", len(train_ds))
print("Validation batches:", len(val_ds))
print("Test batches:", len(test_ds))