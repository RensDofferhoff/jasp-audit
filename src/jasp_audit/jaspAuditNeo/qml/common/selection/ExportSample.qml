// Copyright (C) 2013-2018 University of Amsterdam
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
// You should have received a copy of the GNU Affero General Public
// License along with this program.  If not, see
// <http://www.gnu.org/licenses/>.
//

import QtQuick
import QtQuick.Layouts
import JASP
import JASP.Controls

Section
{
	property bool	enable:	false

	title:						qsTr("Export")

	Group
	{
		enabled:				enable

		ComputedColumnField
		{
			id:					name_indicator
			name:				"name_indicator"
			text:				qsTr("Column name selection result")
			placeholderText:	qsTr("e.g. selected")
			fieldWidth:			120 * preferencesModel.uiScale
			info:				qsTr("When a name is provided, adds the result from the selection analysis in a new column to the active dataset. The new column reflects how many times each transaction is included in the sample.")
		}

		CheckBox
		{
			id:					export_sample
			name:				"export_sample"
			text:				qsTr("Create audit sample dataset")
			info:				qsTr("When checked, creates a live analysis-linked workspace dataset containing the selected audit sample.")
		}

		TextField
		{
			id:					export_dataset_title
			name:				"export_dataset_title"
			label:				qsTr("Dataset title")
			placeholderText:	qsTr("Audit Sample")
			enabled:			export_sample.checked
			fieldWidth:			180 * preferencesModel.uiScale
			info:				qsTr("Optional workspace tab title for the generated audit sample dataset.")
		}
	}
}
