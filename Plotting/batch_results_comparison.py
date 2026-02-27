# Example input
# list1 = ['14', '264', '272', '278', '28', '330', '39', '419', '477', '62', '70', '71', '85']
# list2 = ['106', '129', '14', '143', '153', '164', '173', '198', '199', '200', '213', '219', '228', '234', '236', '243', '245', '246', '264', '270', '272', '274', '278', '28', '283', '288', '296', '298', '300', '313', '327', '330', '352', '368', '369', '379', '38', '39', '391', '398', '41', '417', '418', '419', '427', '433', '438', '444', '461', '466', '467', '473', '477', '486', '52', '61', '62', '64', '66', '68', '70', '71', '85', '88']

list1 = ['14', '264', '272', '278', '28', '330', '39', '419', '477', '62', '70', '71', '85']
list2 = ['14', '158', '213', '219', '264', '272', '275', '278', '28', '286', '330', '373', '39', '4', '412', '419', '433', '450', '477', '490', '62', '68', '70', '71', '76', '85', '88']

# --- Sort both lists numerically ---
sorted_list1 = sorted(list1, key=int)
sorted_list2 = sorted(list2, key=int)

print("Sorted List 1:", sorted_list1)
print("Sorted List 2:", sorted_list2)

# --- Convert to sets of ints for comparison ---
set1 = set(map(int, list1))
set2 = set(map(int, list2))

# --- Find differences ---
only_in_list2 = sorted(set2 - set1)
only_in_list1 = sorted(set1 - set2)

print("In List 2 but not in List 1:", only_in_list2)
print("In List 1 but not in List 2:", only_in_list1)

# Common elements
common_elements = sorted(set1 & set2)
print("Common elements:", common_elements)
